"""TotalSegmentator v2 -> 2D slice dataset with label maps (TotalSeg-RP).

Display convention (verified at build time by the liver/spleen check):
  canonical RAS+ array (nibabel.as_closest_canonical), +i -> patient Right, +j -> Anterior, +k -> Superior.
  AXIAL radiological display:   row r = anterior (top) -> posterior, col c = patient right (left of screen) -> patient left
                                 img[r, c] = vol[nx-1-c, ny-1-r, k]
  CORONAL radiological display: row r = superior (top) -> inferior, col c = patient right (screen left) -> patient left
                                 img[r, c] = vol[nx-1-c, j, nz-1-r]
Label ids follow the MIRP benchmark table (TotalSegmentator indices, vertebrae grouped as 26, ribs as 92/93).
"""
import io, json, struct, zlib, gzip
import numpy as np

URL = "https://zenodo.org/records/10047292/files/Totalsegmentator_dataset_v201.zip?download=1"

MIRP_IDS = {
    "spleen": 1, "kidney_right": 2, "kidney_left": 3, "gallbladder": 4, "liver": 5, "stomach": 6, "pancreas": 7,
    "adrenal_gland_right": 8, "adrenal_gland_left": 9, "lung_upper_lobe_left": 10, "lung_lower_lobe_left": 11,
    "lung_upper_lobe_right": 12, "lung_middle_lobe_right": 13, "lung_lower_lobe_right": 14, "esophagus": 15,
    "trachea": 16, "thyroid_gland": 17, "small_bowel": 18, "duodenum": 19, "colon": 20, "urinary_bladder": 21,
    "prostate": 22, "kidney_cyst_left": 23, "kidney_cyst_right": 24, "sacrum": 25, "vertebrae": 26, "heart": 51,
    "aorta": 52, "pulmonary_vein": 53, "brachiocephalic_trunk": 54, "subclavian_artery_right": 55,
    "subclavian_artery_left": 56, "common_carotid_artery_right": 57, "common_carotid_artery_left": 58,
    "brachiocephalic_vein_left": 59, "brachiocephalic_vein_right": 60, "atrial_appendage_left": 61,
    "superior_vena_cava": 62, "inferior_vena_cava": 63, "portal_vein_and_splenic_vein": 64, "iliac_artery_left": 65,
    "iliac_artery_right": 66, "iliac_vena_left": 67, "iliac_vena_right": 68, "humerus_left": 69, "humerus_right": 70,
    "scapula_left": 71, "scapula_right": 72, "clavicula_left": 73, "clavicula_right": 74, "femur_left": 75,
    "femur_right": 76, "hip_left": 77, "hip_right": 78, "spinal_cord": 79, "gluteus_maximus_left": 80,
    "gluteus_maximus_right": 81, "gluteus_medius_left": 82, "gluteus_medius_right": 83, "gluteus_minimus_left": 84,
    "gluteus_minimus_right": 85, "autochthon_left": 86, "autochthon_right": 87, "iliopsoas_left": 88,
    "iliopsoas_right": 89, "brain": 90, "skull": 91, "rib_left": 92, "rib_right": 93, "sternum": 116,
    "costal_cartilages": 117,
}
ID2NAME = {v: k for k, v in MIRP_IDS.items()}


def ts_to_id(name):
    if name.startswith("vertebrae_"):
        return 26
    if name.startswith("rib_left_"):
        return 92
    if name.startswith("rib_right_"):
        return 93
    return MIRP_IDS.get(name)


def fetch_span(session, start, end, tries=8):
    import time
    for t in range(tries):
        try:
            r = session.get(URL, headers={"Range": f"bytes={start}-{end}"}, timeout=600)
            if r.status_code == 206 and len(r.content) == end - start + 1:
                return r.content
            wait = 20 * (t + 1) if r.status_code == 429 else 5 * (t + 1)
        except Exception:
            wait = 10 * (t + 1)
        time.sleep(wait)
    raise IOError(f"range fetch failed {start}-{end}")


def split_members(blob, span_start, members):
    """members: [[filename, header_offset, size]] (stored, uncompressed). Returns {filename: bytes}."""
    out = {}
    for fn, off, size in members:
        if size == 0 or fn.endswith("/"):
            continue
        o = off - span_start
        assert blob[o:o + 4] == b"PK\x03\x04", fn
        meth = struct.unpack("<H", blob[o + 8:o + 10])[0]
        nl, el = struct.unpack("<HH", blob[o + 26:o + 30])
        d = blob[o + 30 + nl + el:o + 30 + nl + el + size]
        out[fn] = zlib.decompress(d, -15) if meth == 8 else d
    return out


def load_nii(b):
    import nibabel as nib
    fh = nib.FileHolder(fileobj=io.BytesIO(gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b))
    img = nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
    return nib.as_closest_canonical(img)


def window(hu, level=40, width=400):
    lo, hi = level - width / 2, level + width / 2
    return (np.clip((hu - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def axial_display(vol2d_ij):
    """vol2d_ij: [nx, ny] at fixed k -> display [ny, nx]."""
    return np.flip(vol2d_ij, (0, 1)).T


def coronal_display(vol2d_ik):
    """vol2d_ik: [nx, nz] at fixed j -> display [nz, nx]."""
    return np.flip(vol2d_ik, (0, 1)).T


def resize_square(img, size, order):
    """Pad to square (constant background) then resize to size x size."""
    from PIL import Image
    h, w = img.shape
    m = max(h, w)
    pad_val = 0
    canvas = np.full((m, m), pad_val, dtype=img.dtype)
    y0, x0 = (m - h) // 2, (m - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = img
    res = Image.NEAREST if order == 0 else Image.BILINEAR
    return np.array(Image.fromarray(canvas).resize((size, size), res))


def slice_stats(lab, min_area=150):
    """Per-structure area, centroid (x=col, y=row), bbox, n components (8-conn) for a display-space label map."""
    from scipy import ndimage
    stats = {}
    for cid in np.unique(lab):
        if cid == 0:
            continue
        m = lab == cid
        a = int(m.sum())
        if a < min_area:
            continue
        ncomp = ndimage.label(m, structure=np.ones((3, 3)))[1]
        ys, xs = np.nonzero(m)
        stats[int(cid)] = dict(area=a, cx=float(xs.mean()), cy=float(ys.mean()), ncomp=int(ncomp),
                               bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())])
    return stats


def mri_scale(x, lo=None, hi=None):
    return (np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def process_subject(files, sid, size=512, ax_step_mm=6.0, n_cor=4, min_struct=4, modality="ct"):
    """Returns list of (meta, img_uint8, lab_uint8) slices in display space."""
    ct = files.get(f"{sid}/ct.nii.gz")
    img = load_nii(ct)
    hu = np.asarray(img.dataobj, dtype=np.float32)
    if modality == "mri":
        fg = hu[hu > np.percentile(hu, 50)]
        lo, hi = float(np.percentile(hu, 0.5)), float(np.percentile(fg, 99.5)) if fg.size else float(hu.max())
        win = lambda a: mri_scale(a, lo, hi)
        body_thr = float(np.percentile(hu, 30))
    else:
        win = window
        body_thr = -500
    zooms = img.header.get_zooms()[:3]
    lab = np.zeros(hu.shape, dtype=np.uint8)
    for fn, b in files.items():
        if "/segmentations/" not in fn or not fn.endswith(".nii.gz"):
            continue
        cid = ts_to_id(fn.split("/")[-1][:-7])
        if cid is None:
            continue
        m = np.asarray(load_nii(b).dataobj) > 0
        if m.shape != lab.shape:
            continue
        lab[m] = cid
    out = []
    nx, ny, nz = hu.shape
    # axial slices every ax_step_mm
    step = max(1, int(round(ax_step_mm / float(zooms[2]))))
    for k in range(0, nz, step):
        L = axial_display(lab[:, :, k])
        if len(np.unique(L)) - 1 < min_struct:
            continue
        H = axial_display(hu[:, :, k])
        sx, sy = float(zooms[0]), float(zooms[1])
        if abs(sx - sy) > 1e-3 * max(sx, sy) * 50:
            continue
        Iw = resize_square(win(H), size, 1)
        Lw = resize_square(L, size, 0)
        st = slice_stats(Lw)
        if len(st) < min_struct:
            continue
        out.append((dict(sid=sid, plane="axial", index=int(k), spacing=[sx, sy], stats=st), Iw, Lw))
    # coronal slices at evenly spaced j through the body (resample z to x spacing)
    from scipy import ndimage
    body = (hu > body_thr).any(axis=(0, 2))
    js = np.nonzero(body)[0]
    if len(js) > 10:
        for j in np.linspace(js[0] + 0.3 * (js[-1] - js[0]), js[0] + 0.7 * (js[-1] - js[0]), n_cor).astype(int):
            H = hu[:, j, :]
            L = lab[:, j, :]
            fz = float(zooms[2]) / float(zooms[0])
            if abs(fz - 1) > 1e-3:
                H = ndimage.zoom(H, (1, fz), order=1)
                L = ndimage.zoom(L, (1, fz), order=0)
            Hd, Ld = coronal_display(H), coronal_display(L)
            if len(np.unique(Ld)) - 1 < min_struct:
                continue
            Iw = resize_square(win(Hd), size, 1)
            Lw = resize_square(Ld, size, 0)
            st = slice_stats(Lw)
            if len(st) < min_struct:
                continue
            out.append((dict(sid=sid, plane="coronal", index=int(j), spacing=[float(zooms[0])] * 2, stats=st), Iw, Lw))
    return out


def remote_members(session=None, url=URL, size=None, tail_n=40 << 20):
    """Parse the remote zip central directory; returns {sid: {"span": [start, end], "files": [[fn, off, size]]}}, meta bytes."""
    import requests, zipfile, collections
    session = session or requests.Session()
    if size is None:
        size = int(session.head(url, allow_redirects=True, timeout=60).headers["content-length"])
    tail = fetch_tail(session, url, size, tail_n)

    class TailFile(io.RawIOBase):
        def __init__(s): s.pos = 0
        def seekable(s): return True
        def readable(s): return True
        def tell(s): return s.pos
        def seek(s, off, wh=0):
            s.pos = off if wh == 0 else (s.pos + off if wh == 1 else size + off); return s.pos
        def read(s, n=-1):
            st = s.pos - (size - tail_n)
            b = tail[st:(st + n if n >= 0 else None)]; s.pos += len(b); return b
    z = zipfile.ZipFile(TailFile())
    sub = collections.defaultdict(list); meta = None
    for i in z.infolist():
        p = i.filename.split("/")
        if len(p) >= 2 and p[0].startswith("s") and p[1]:
            sub[p[0]].append(i)
        elif i.filename.endswith("meta.csv"):
            meta = i
    out = {}
    for s_, L in sub.items():
        L = sorted(L, key=lambda x: x.header_offset)
        st = L[0].header_offset
        en = L[-1].header_offset + 30 + len(L[-1].filename.encode()) + 512 + L[-1].compress_size
        out[s_] = {"span": [st, min(en, size - 1)], "files": [[x.filename, x.header_offset, x.compress_size] for x in L]}
    return out


def fetch_tail(session, url, size, n):
    import time
    for t in range(8):
        try:
            r = session.get(url, headers={"Range": f"bytes={size - n}-{size - 1}"}, timeout=600)
            if r.status_code == 206 and len(r.content) == n:
                return r.content
        except Exception:
            pass
        time.sleep(10 * (t + 1))
    raise IOError("tail fetch failed")
