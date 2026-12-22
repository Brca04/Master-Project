"""
prepare_imagenet30.py -- unpack the manually downloaded ImageNet-30 archive into data/imagenet-30.

Save the archive from the VIBE README's SharePoint link (imagenet30.tar.gz, older name
imagenet_subset.tar.gz) into the data/ folder. The start scripts call this file every
time they start; it does nothing if data/imagenet-30 already exists or no archive is there.

Result:  data/imagenet-30/train/<class>/*.JPEG   and   data/imagenet-30/test/<class>/*.JPEG
(the layout the VIBE code and our scripts expect), whatever the archive's top folder is called.

    python prepare_imagenet30.py              # uses ./data
    python prepare_imagenet30.py --data-root D:/datasets
"""
import argparse
import shutil
import tarfile
from pathlib import Path


def find_split_root(base: Path, max_depth: int = 3):
    """First folder at or below `base` (up to max_depth levels) that has both train/ and test/."""
    frontier = [base]
    for _ in range(max_depth + 1):
        nxt = []
        for d in frontier:
            if (d / "train").is_dir() and (d / "test").is_dir():
                return d
            nxt += [p for p in d.iterdir() if p.is_dir()]
        frontier = nxt
    return None


def prepare(data_root: Path) -> bool:
    target = data_root / "imagenet-30"
    if (target / "train").is_dir() and (target / "test").is_dir():
        return True                                    # already done

    # an already-extracted folder with another name? just rename it
    if data_root.is_dir():
        for d in data_root.iterdir():
            if d.is_dir() and d.name != "imagenet-30" and "imagenet" in d.name.lower() and "imagenette" not in d.name.lower():
                found = find_split_root(d)
                if found is not None:
                    print(f"ImageNet-30: using extracted folder {found} -> {target}")
                    shutil.move(str(found), str(target))
                    return True

    archives = sorted(p for p in data_root.glob("*.tar*")
                      if "imagenet" in p.name.lower() and "imagenette" not in p.name.lower())
    if not archives:
        return False                                   # nothing downloaded yet: stay silent

    archive = archives[0]
    tmp = data_root / "_imagenet30_extract"
    print(f"ImageNet-30: extracting {archive.name} ({archive.stat().st_size / 1024**3:.1f} GB), "
          f"this takes a few minutes ...")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with tarfile.open(archive) as tf:
        # filter="data" refuses absolute paths, ".." and links that leave the folder
        try:
            tf.extractall(tmp, filter="data")
        except TypeError:                              # Python < 3.12 has no filter argument
            tf.extractall(tmp)
    found = find_split_root(tmp)
    if found is None:
        print(f"ImageNet-30: no folder with train/ and test/ inside {archive.name}; left it in {tmp}")
        return False
    shutil.move(str(found), str(target))
    shutil.rmtree(tmp, ignore_errors=True)
    n_train = sum(1 for _ in (target / "train").rglob("*") if _.is_file())
    n_test = sum(1 for _ in (target / "test").rglob("*") if _.is_file())
    n_cls = sum(1 for p in (target / "train").iterdir() if p.is_dir())
    print(f"ImageNet-30 ready: {target}  ({n_cls} classes, {n_train} train / {n_test} test images)")
    print(f"You can delete {archive} now to free space.")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    prepare(Path(ap.parse_args().data_root))
