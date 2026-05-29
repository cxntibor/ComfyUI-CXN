from __future__ import annotations

import logging

import cv2
import numpy as np
import torch
from skimage.color import rgb2lab, deltaE_ciede2000
from skimage.metrics import structural_similarity

log = logging.getLogger(__name__)


class ImageDifference:
    """CXN Image Difference

    Compares an *original* image against an *edited* image, detects only the
    regions that actually changed, and blends those edits back onto the
    original — preserving quality in untouched areas.

    Parameters
    ----------
    sensitivity
        Detection threshold in ∆E₂₀₀₀ units (perceptual colour distance).
        1 ≈ smallest difference a trained eye can see under ideal conditions.
        2–4  = subtle retouching.  6–12 = obvious structural edits.
        A global-shift compensation step automatically handles tone grades /
        exposure changes so the number stays meaningful regardless of the edit.

    feather_size
        Edge-softness in pixels.  Drives mask expansion, blur radius and sigma
        together from a single value.  0 = hard binary mask.

    manual_mask
        Optional 1-channel mask that overrides automatic detection entirely.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "original_image": ("IMAGE",),
                "edited_image":   ("IMAGE",),
                "sensitivity": ("FLOAT", {
                    "default": 6.0,
                    "min":     0.5,
                    "max":     20.0,
                    "step":    0.5,
                    "display": "slider",
                    "tooltip": (
                        "Perceptual detection threshold in ΔE₂₀₀₀ units. "
                        "1 = barely visible, 3 = subtle edit, 10 = major change."
                    ),
                }),
                "feather_size": ("INT", {
                    "default": 3,
                    "min":     0,
                    "max":     100,
                    "step":    1,
                    "tooltip": "Edge softness in pixels (0–3 for removals, 5–15 for additions).",
                }),
            },
            "optional": {
                "manual_mask": ("MASK", {
                    "tooltip": "Override automatic detection with a custom 1-channel mask.",
                }),
            },
        }

    RETURN_TYPES  = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES  = ("merged_image", "difference_mask", "preview_diff")
    FUNCTION      = "merge_diff"
    CATEGORY      = "image/postprocessing"

    # ── Tensor ↔ numpy ────────────────────────────────────────────────────

    @staticmethod
    def _to_uint8(arr: np.ndarray) -> np.ndarray:
        if arr.dtype == np.uint8:
            return arr
        return np.clip(arr * 255.0, 0, 255).astype(np.uint8)

    def _tensor_to_list(self, tensor) -> list[np.ndarray]:
        """Convert a (batched) ComfyUI IMAGE tensor to a list of HxWxC uint8 arrays."""
        arr = tensor.detach().cpu().numpy()
        if arr.ndim == 3:           # single image without batch dim
            arr = arr[np.newaxis]
        return [self._to_uint8(arr[i, :, :, :3]) for i in range(arr.shape[0])]

    def _list_to_tensor(self, arrays: list[np.ndarray]) -> torch.Tensor:
        """Convert a list of HxWxC uint8/float32 arrays to a batched ComfyUI tensor."""
        parts = []
        for a in arrays:
            f = (a.astype(np.float32) / 255.0) if a.dtype == np.uint8 else a.astype(np.float32)
            parts.append(torch.from_numpy(np.ascontiguousarray(f[np.newaxis])))
        return torch.cat(parts, dim=0)

    def _prepare_manual_masks(self, manual_mask, batch_size: int) -> list[np.ndarray] | None:
        """Normalise optional manual mask tensors into a per-item uint8 list."""
        if manual_mask is None:
            return None
        arr = manual_mask.detach().cpu().numpy()
        if arr.ndim == 2:
            masks = [np.clip(arr * 255.0, 0, 255).astype(np.uint8)]
        elif arr.ndim == 3:
            masks = [np.clip(arr[i] * 255.0, 0, 255).astype(np.uint8) for i in range(arr.shape[0])]
        else:
            raise ValueError(f"manual_mask must be 2D or 3D, got {arr.ndim}D")
        if len(masks) == 1:
            return masks * batch_size
        return (masks * batch_size)[:batch_size]

    def _masks_to_tensor(self, masks: list[np.ndarray]) -> torch.Tensor:
        """Convert a list of HxW uint8 masks to a batched ComfyUI MASK tensor."""
        parts = [
            torch.from_numpy(np.expand_dims(m.astype(np.float32) / 255.0, axis=0))
            for m in masks
        ]
        return torch.cat(parts, dim=0)

    # ── Change detection ──────────────────────────────────────────────────

    def _detect_changes(
        self,
        original: np.ndarray,
        edited:   np.ndarray,
        sensitivity: float,
    ) -> np.ndarray:
        """Perceptual change detection using ∆E₂₀₀₀ with global-shift compensation.

        ∆E₂₀₀₀ is the ISO/CIE standard for measuring perceptual colour distance.
        It accounts for the nonlinear sensitivity of human vision across hue, chroma
        and lightness, making ``sensitivity`` directly interpretable: 1.0 ≈ the
        threshold of perception under controlled conditions.

        Global-shift compensation: a tone grade or exposure adjustment shifts every
        pixel's ∆E above zero.  We subtract the median ∆E so only pixels that changed
        *relative to their neighbourhood* exceed the threshold.  The correction kicks
        in only when the median shift is substantial (> sensitivity / 2) to avoid
        suppressing real subtle edits.
        """
        h, w = original.shape[:2]

        # Downsample to at most 1024px on the long edge for detection.
        # ∆E₂₀₀₀ is O(pixels) on CPU; at 25% linear scale (4K→1K) this is
        # ~16× faster with no meaningful loss — the mask is feathered anyway.
        max_side = 1024
        scale    = min(1.0, max_side / max(h, w))
        if scale < 1.0:
            small_h = max(1, int(round(h * scale)))
            small_w = max(1, int(round(w * scale)))
            orig_small = cv2.resize(original, (small_w, small_h), interpolation=cv2.INTER_AREA)
            edit_small = cv2.resize(edited,   (small_w, small_h), interpolation=cv2.INTER_AREA)
        else:
            orig_small, edit_small = original, edited

        orig_lab = rgb2lab(orig_small.astype(np.float32) / 255.0)
        edit_lab = rgb2lab(edit_small.astype(np.float32) / 255.0)

        delta_e = deltaE_ciede2000(orig_lab, edit_lab).astype(np.float32)

        # Global-shift compensation using foreground-only median.
        # A white studio/product background has ΔE≈0 and dilutes the global
        # median, causing it to under-estimate the real grade shift in the
        # content area (e.g. gray denim re-graded to black).  Computing the
        # median only over non-background pixels gives an accurate offset so
        # that a whole-image exposure/colour-grade change subtracts out cleanly,
        # leaving only locally-unusual differences (tag, badge, red eye).
        gray_orig  = cv2.cvtColor(orig_small, cv2.COLOR_RGB2GRAY)
        fg_pixels  = delta_e[gray_orig < 230]          # exclude bright background
        median_shift = float(np.median(fg_pixels)) if fg_pixels.size > 100 \
                       else float(np.median(delta_e))
        if median_shift > sensitivity * 0.5:
            delta_e = np.maximum(0.0, delta_e - median_shift)

        de_mask = (delta_e > sensitivity).astype(np.uint8) * 255

        # SSIM structural difference — catches texture/sharpness/contrast changes
        # that ΔE₂₀₀₀ can miss (same hue, different structure).
        # win_size=7 is a good balance: small enough to localise, large enough to
        # avoid noise.  Threshold 0.45 sits above typical AI texture-regeneration
        # jitter (~0.41 max for unchanged hair/fabric) but below real structural
        # edits (red eye SSIM diff ~0.56, badge removal ~0.5+).
        _, ssim_map = structural_similarity(
            orig_small.astype(np.float32) / 255.0,
            edit_small.astype(np.float32) / 255.0,
            full=True,
            channel_axis=2,
            data_range=1.0,
            win_size=7,
        )
        # ssim_map is (H, W, C) when channel_axis is set — average to (H, W)
        ssim_diff = 1.0 - (ssim_map.mean(axis=-1) if ssim_map.ndim == 3 else ssim_map)
        ssim_mask = (ssim_diff > 0.45).astype(np.uint8) * 255

        # Union: flag a pixel if either colour or structure changed.
        small_mask = cv2.bitwise_or(de_mask, ssim_mask)

        # Zero out a 4px border strip to eliminate resize interpolation artifacts
        # that appear as thin detected edges at image boundaries.
        small_h_cur, small_w_cur = small_mask.shape[:2]
        small_mask[:4, :]  = 0
        small_mask[-4:, :] = 0
        small_mask[:, :4]  = 0
        small_mask[:, -4:] = 0

        # Foreground-aware gating: identify the external background (the bright
        # region connected to image borders) then erode the foreground inward by
        # ~7 px.  Any detection that lies within 7 px of a content–background
        # boundary is zeroed.  This eliminates wide edge bands caused by rendering
        # shifts at high-contrast silhouettes (shirt-on-white, person-on-white)
        # without touching interior detections (text, badge, eye iris).
        gray_orig = cv2.cvtColor(orig_small, cv2.COLOR_RGB2GRAY)
        is_bright = (gray_orig > 230).astype(np.uint8) * 255
        n_bg, lbl_bg, _, _ = cv2.connectedComponentsWithStats(is_bright, connectivity=8)
        border_labels: set[int] = set()
        for row in (lbl_bg[0], lbl_bg[-1]):
            border_labels.update(int(v) for v in np.unique(row) if v > 0)
        for col in (lbl_bg[:, 0], lbl_bg[:, -1]):
            border_labels.update(int(v) for v in np.unique(col) if v > 0)
        if border_labels:
            ext_bg = np.isin(lbl_bg, list(border_labels)).astype(np.uint8) * 255
            fg_mask = cv2.bitwise_not(ext_bg)
            k_gate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            fg_safe = cv2.erode(fg_mask, k_gate)
            small_mask = cv2.bitwise_and(small_mask, fg_safe)

        # Morphological open (erode → dilate): removes remaining thin artifacts.
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        small_mask = cv2.morphologyEx(small_mask, cv2.MORPH_OPEN, k3)

        # Morphological close (dilate → erode): fills small holes within detected
        # regions (e.g. two eye-highlight dots → one solid iris blob).
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        small_mask = cv2.morphologyEx(small_mask, cv2.MORPH_CLOSE, k5)

        # Filter noise blobs at the small scale using a relative area threshold.
        # 0.02 % of the (downsampled) image area is robust across resolutions:
        # a red eye at 4K→1024px is ~230 px²; noise clusters are typically < 50 px².
        min_area = max(1, int(small_h_cur * small_w_cur * 0.0002))
        small_mask = self._filter_small_regions(small_mask, min_area)

        # Upsample binary mask back to full resolution
        if scale < 1.0:
            return cv2.resize(small_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        return small_mask

    def _filter_small_regions(self, mask: np.ndarray, min_area: int) -> np.ndarray:
        """Remove isolated change blobs smaller than *min_area* pixels²."""
        if min_area <= 0:
            return mask
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out = np.zeros_like(mask)
        for i in range(1, n):   # label 0 is background
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                out[labels == i] = 255
        return out

    def _refine_mask(self, mask: np.ndarray, feather_size: int) -> np.ndarray:
        """Refine the binary mask using a single *feather_size* parameter.

        Pipeline:
          1. Morphological close  – fill small holes in detected regions.
          2. Morphological open   – remove isolated speckle noise.
          3. Dilation             – expand by feather_size // 3 to cover halos.
          4. Gaussian blur        – feather_size controls both kernel and sigma.

        All three mask-edge operations (expand / blur / feather) are unified so
        the user needs only one knob.
        """
        if feather_size > 0:
            expand = max(1, feather_size // 3)
            ek = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (expand * 2 + 1, expand * 2 + 1)
            )
            mask = cv2.dilate(mask, ek, iterations=1)

            bk = feather_size * 2 + 1          # must be odd
            mask = cv2.GaussianBlur(mask, (bk, bk), feather_size / 3.0)

        return mask

    # ── Blending ──────────────────────────────────────────────────────────

    def _alpha_blend(
        self,
        source: np.ndarray,
        target: np.ndarray,
        mask:   np.ndarray,
    ) -> np.ndarray:
        """Linear alpha composite: target × (1−α) + source × α."""
        a = (mask.astype(np.float32) / 255.0)[:, :, np.newaxis]
        return np.clip(
            target.astype(np.float32) * (1 - a) + source.astype(np.float32) * a,
            0, 255,
        ).astype(np.uint8)

    def _laplacian_pyramid_blend(
        self,
        source: np.ndarray,
        target: np.ndarray,
        mask:   np.ndarray,
    ) -> np.ndarray:
        """Proper Laplacian pyramid blending.

        Builds separate Laplacian (band-pass) pyramids for source and target and a
        Gaussian pyramid for the mask, blends each frequency band independently, then
        reconstructs.  This eliminates the low-frequency colour seams that plain alpha
        blending produces at mask boundaries.

        A naive per-level alpha blend on *Gaussian* pyramids (the common mistake) sums
        pyramid levels during reconstruction, producing out-of-range values and blurry
        double-counting artefacts.  The correct approach differences adjacent Gaussian
        levels to get band-pass (Laplacian) images, blends those, then upsamples and
        adds — preserving each frequency band independently.
        """
        try:
            src = source.astype(np.float32)
            tgt = target.astype(np.float32)
            msk = mask.astype(np.float32) / 255.0

            h, w = src.shape[:2]
            max_levels = max(1, int(np.floor(np.log2(min(h, w)))) - 1)
            levels = min(6, max_levels)

            # Gaussian pyramid for the mask
            gp_msk = [msk]
            for _ in range(levels):
                gp_msk.append(cv2.pyrDown(gp_msk[-1]))

            def build_laplacian(img: np.ndarray) -> list[np.ndarray]:
                gp = [img]
                for _ in range(levels):
                    gp.append(cv2.pyrDown(gp[-1]))
                lp = []
                for i in range(levels):
                    up = cv2.pyrUp(gp[i + 1], dstsize=(gp[i].shape[1], gp[i].shape[0]))
                    lp.append(gp[i] - up)
                lp.append(gp[levels])   # base (lowest-resolution) level — not differenced
                return lp

            lp_src = build_laplacian(src)
            lp_tgt = build_laplacian(tgt)

            # Blend each frequency band with the corresponding mask resolution
            lp_blend = []
            for i in range(levels + 1):
                m = gp_msk[i]
                if m.ndim == 2:
                    m = m[:, :, np.newaxis]
                lp_blend.append(lp_tgt[i] * (1 - m) + lp_src[i] * m)

            # Reconstruct by collapsing the blended Laplacian pyramid
            result = lp_blend[levels]
            for i in range(levels - 1, -1, -1):
                result = cv2.pyrUp(result, dstsize=(lp_blend[i].shape[1], lp_blend[i].shape[0]))
                result = result + lp_blend[i]

            return np.clip(result, 0, 255).astype(np.uint8)

        except Exception as exc:
            log.warning("Laplacian pyramid blend failed (%s), falling back to alpha", exc)
            return self._alpha_blend(source, target, mask)

    def _poisson_blend(
        self,
        source: np.ndarray,
        target: np.ndarray,
        mask:   np.ndarray,
    ) -> np.ndarray:
        """Poisson / seamless-clone blending with robust centre detection.

        Works on a tight crop around the mask bounding box rather than the full
        image.  This avoids the ROI assertion failures that OpenCV's seamlessClone
        produces on very large images, keeps memory use low, and lets the padding
        be proportional to the *region* size rather than the full image.

        Pipeline:
          1. Find mask bounding box; expand by PAD pixels on all sides.
          2. Run seamlessClone on that crop only.
          3. Paste the cloned crop back into a copy of target.
          4. Alpha-composite the result over target using the soft mask to remove
             ringing artefacts at the boundary.

        Falls back to Laplacian pyramid blending on any failure.
        """
        try:
            if source.shape != target.shape:
                raise ValueError(f"shape mismatch {source.shape} vs {target.shape}")

            binary = (mask > 127).astype(np.uint8) * 255
            if binary.max() == 0:
                return target

            H, W = binary.shape

            # Bounding box of the mask
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            bx, by, bw, bh = cv2.boundingRect(np.vstack(contours))

            # Pad generously around the bounding box so seamlessClone has room
            pad = max(32, max(bw, bh) // 4)
            x0 = max(0, bx - pad)
            y0 = max(0, by - pad)
            x1 = min(W, bx + bw + pad)
            y1 = min(H, by + bh + pad)

            src_crop = source[y0:y1, x0:x1]
            dst_crop = target[y0:y1, x0:x1]
            msk_crop = binary[y0:y1, x0:x1]

            ch, cw = src_crop.shape[:2]

            # If the mask still touches the crop border, add reflect padding
            if (msk_crop[0, :].any() or msk_crop[-1, :].any() or
                    msk_crop[:, 0].any() or msk_crop[:, -1].any()):
                rpad   = max(16, max(ch, cw) // 8)
                src_crop = cv2.copyMakeBorder(src_crop, rpad, rpad, rpad, rpad, cv2.BORDER_REFLECT_101)
                dst_crop = cv2.copyMakeBorder(dst_crop, rpad, rpad, rpad, rpad, cv2.BORDER_REFLECT_101)
                msk_crop = cv2.copyMakeBorder(msk_crop, rpad, rpad, rpad, rpad, cv2.BORDER_CONSTANT, value=0)
                ch2, cw2 = src_crop.shape[:2]
            else:
                rpad = 0
                ch2, cw2 = ch, cw

            # Centre = pixel farthest from mask boundary in the crop
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            inner  = cv2.erode(msk_crop, kernel, iterations=1)
            if inner.max() == 0:
                inner = msk_crop
            dist       = cv2.distanceTransform(inner, cv2.DIST_L2, 5)
            cy, cx     = np.unravel_index(np.argmax(dist), dist.shape)
            cx = int(max(1, min(int(cx), cw2 - 2)))
            cy = int(max(1, min(int(cy), ch2 - 2)))

            cloned_crop = cv2.seamlessClone(src_crop, dst_crop, msk_crop, (cx, cy), cv2.NORMAL_CLONE)

            if rpad > 0:
                cloned_crop = cloned_crop[rpad:rpad + ch, rpad:rpad + cw]

            # Paste crop back into a full-size copy of target
            result = target.copy()
            result[y0:y1, x0:x1] = cloned_crop

            # Soft alpha pass: removes ringing while keeping seamless interior
            return self._alpha_blend(result, target, mask)

        except Exception as exc:
            log.warning("Poisson blend failed (%s), falling back to Laplacian pyramid", exc)
            return self._laplacian_pyramid_blend(source, target, mask)

    def _auto_blend(
        self,
        source: np.ndarray,
        target: np.ndarray,
        mask:   np.ndarray,
    ) -> np.ndarray:
        """Auto-select blend method based on change type and region size.

        Three paths:
          • Small region (< 5 % of image) → alpha blend.
            Laplacian pyramid builds coarse scales larger than the mask, creating
            a blur halo around tiny edits (e.g. a red eye on a 4K image).
          • Removal (edited region more uniform than original) → alpha blend.
            Laplacian would smear the high-contrast removed content at edges.
          • Large addition → Laplacian pyramid for seamless transitions.
        """
        region      = mask > 127
        region_frac = region.sum() / mask.size
        if region_frac < 0.05:
            log.debug("Small region (%.2f%%), using alpha blend", region_frac * 100)
            return self._alpha_blend(source, target, mask)
        if region.any():
            orig_std = float(target[region].astype(np.float32).std())
            edit_std = float(source[region].astype(np.float32).std())
            if edit_std < orig_std * 0.7:
                log.debug("Auto-detected removal (edit_std=%.1f < orig_std=%.1f), using alpha", edit_std, orig_std)
                return self._alpha_blend(source, target, mask)
        log.debug("Auto-detected large addition, using Laplacian pyramid")
        return self._laplacian_pyramid_blend(source, target, mask)

    def _blend(
        self,
        source:  np.ndarray,
        target:  np.ndarray,
        mask:    np.ndarray,
        quality: str,
    ) -> np.ndarray:
        if quality == "fast":
            return self._alpha_blend(source, target, mask)
        if quality == "poisson":
            return self._poisson_blend(source, target, mask)
        # "best": Laplacian pyramid — handles hard edges, logos, patches and
        # soft gradients equally well without the Poisson colour-pull artefact.
        return self._laplacian_pyramid_blend(source, target, mask)

    # ── Preview ───────────────────────────────────────────────────────────

    def _make_preview(
        self,
        original: np.ndarray,
        edited:   np.ndarray,
        mask:     np.ndarray,
    ) -> np.ndarray:
        """Overlay a red tint on the original to show which regions were merged."""
        a    = (mask.astype(np.float32) / 255.0)[:, :, np.newaxis]
        tint = np.array([255, 100, 100], dtype=np.float32)
        out  = original.astype(np.float32) * (1 - a * 0.35) + tint * (a * 0.35)
        return np.clip(out, 0, 255).astype(np.uint8)

    # ── Main entry point ──────────────────────────────────────────────────

    def merge_diff(
        self,
        original_image,
        edited_image,
        sensitivity:  float,
        feather_size: int,
        manual_mask=None,
    ):
        """Detect changes, refine the mask, blend, and return results."""
        originals = self._tensor_to_list(original_image)
        editeds   = self._tensor_to_list(edited_image)

        if len(originals) == 1 and len(editeds) > 1:
            log.info("Broadcasting single original to batch size %d", len(editeds))
            originals = originals * len(editeds)
        elif len(originals) != len(editeds):
            raise ValueError(
                f"Batch size mismatch: {len(originals)} originals vs {len(editeds)} edits"
            )

        batch         = len(editeds)
        manual_masks  = self._prepare_manual_masks(manual_mask, batch)

        results, diff_masks, previews = [], [], []

        for i in range(batch):
            orig = originals[i]
            edit = editeds[i]

            if orig.shape != edit.shape:
                log.warning("Resizing edited[%d] from %s to %s", i, edit.shape, orig.shape)
                edit = cv2.resize(edit, (orig.shape[1], orig.shape[0]))

            if manual_masks is not None:
                raw_mask = manual_masks[i]
                if raw_mask.shape != orig.shape[:2]:
                    raw_mask = cv2.resize(
                        raw_mask, (orig.shape[1], orig.shape[0]),
                        interpolation=cv2.INTER_LINEAR,
                    )
            else:
                raw_mask = self._detect_changes(orig, edit, sensitivity)

            refined = self._refine_mask(raw_mask, feather_size)
            merged  = self._auto_blend(edit, orig, refined)
            preview = self._make_preview(orig, edit, refined)

            results.append(merged)
            diff_masks.append(refined)
            previews.append(preview)

        return (
            self._list_to_tensor(results),
            self._masks_to_tensor(diff_masks),
            self._list_to_tensor(previews),
        )
