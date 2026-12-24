"""Prepare only the application's dedicated Wine prefix using pinned upstream releases."""

import hashlib
import os
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ARTIFACTS = {
    "python.zip": (
        "https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip",
        "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3",
    ),
    "nvidia-libs.tar.xz": (
        "https://github.com/SveSop/nvidia-libs/releases/download/v1.0.5/nvidia-libs-v1.0.5.tar.xz",
        "17d4fdfc59bdad4e8425fbd75df1f2828b8e7d6f1ef6434881be47447f78f8de",
    ),
    "dxvk.tar.gz": (
        "https://github.com/doitsujin/dxvk/releases/download/v3.1.1/dxvk-3.1.1.tar.gz",
        "40565b4a724aadc4433fa4e010b4b23916d9b1f1baeee64e17186db94f54e608",
    ),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(cache, name):
    url, expected = ARTIFACTS[name]
    target = cache / name
    if target.is_file() and digest(target) == expected:
        return target
    temp = target.with_suffix(target.suffix + ".part")
    try:
        print(f"Downloading {name} from {url}", flush=True)
        request = urllib.request.Request(
            url, headers={"User-Agent": "vts-nvidia-linux/0.3.0"}
        )
        with (
            urllib.request.urlopen(request, timeout=60) as stream,
            temp.open("wb") as out,
        ):
            shutil.copyfileobj(stream, out)
        if digest(temp) != expected:
            raise RuntimeError(f"SHA256 mismatch: {name}; file rejected")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return target


def install_file(src, target):
    """Replace the prefix-local file, never write through a symlink."""
    temp = target.with_name(target.name + ".new")
    temp.unlink(missing_ok=True)
    shutil.copyfile(src, temp)
    os.replace(temp, target)


def install_link(src, target):
    """Use the upstream nvidia-libs symlink layout for the Wine CUDA relay."""
    temp = target.with_name(target.name + ".new")
    temp.unlink(missing_ok=True)
    temp.symlink_to(src.resolve())
    os.replace(temp, target)


def extract_member(archive, name, destination):
    member = archive.getmember(name)
    if not member.isfile():
        raise RuntimeError(f"Unexpected archive entry: {name}")
    with archive.extractfile(member) as src, destination.open("wb") as out:
        shutil.copyfileobj(src, out)


def prepare_runtime(data):
    cache = data / "downloads"
    cache.mkdir(parents=True, exist_ok=True)
    paths = {name: fetch(cache, name) for name in ARTIFACTS}
    py = data / "winpython"
    py.mkdir(exist_ok=True)
    # The pinned embeddable Python archive contains flat, regular files.
    with zipfile.ZipFile(paths["python.zip"]) as z:
        for member in z.infolist():
            if member.is_dir() or Path(member.filename).name != member.filename:
                raise RuntimeError(f"Unexpected Python archive path: {member.filename}")
            with z.open(member) as src, (py / member.filename).open("wb") as out:
                shutil.copyfileobj(src, out)
    libs = data / "runtime-libs"
    libs.mkdir(exist_ok=True)
    with tarfile.open(paths["nvidia-libs.tar.xz"], "r:*") as t:
        for name in ("nvcuda.dll", "nvapi64.dll"):
            extract_member(t, f"nvidia-libs-v1.0.5/x64/{name}", libs / name)
        extract_member(t, "nvidia-libs-v1.0.5/bin/cudatest.exe", libs / "cudatest.exe")
    with tarfile.open(paths["dxvk.tar.gz"], "r:*") as t:
        for name in ("dxgi.dll", "d3d11.dll"):
            extract_member(t, f"dxvk-3.1.1/x64/{name}", libs / name)
    return libs


def setup(data, prefix, *, dry_run=False, download_only=False):
    print(f"Runtime directory: {data}\nDedicated Wine prefix: {prefix}")
    if dry_run:
        for name, (url, sha) in ARTIFACTS.items():
            print(f"{name}: {url}\n  SHA256 {sha}")
        print(
            "Plan: verify archives; extract portable Python and CUDA/NVAPI/DXVK files; initialize dedicated prefix."
        )
        return
    if not download_only and not shutil.which("wine"):
        raise RuntimeError("Install Wine 10+ and FFmpeg using your distribution first")
    libs = prepare_runtime(data)
    if download_only:
        print("Verified runtime downloaded; no Wine prefix changed.")
        return
    prefix.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, WINEPREFIX=str(prefix), WINEDEBUG="-all")
    if not (prefix / "system.reg").exists():
        subprocess.run(["wineboot", "-u"], env=env, check=True)
    system32 = prefix / "drive_c/windows/system32"
    if not system32.is_dir():
        raise RuntimeError("Wine prefix creation did not produce system32")
    for name in ("nvcuda.dll", "nvapi64.dll", "dxgi.dll", "d3d11.dll"):
        installer = (
            install_link if name in ("nvcuda.dll", "nvapi64.dll") else install_file
        )
        installer(libs / name, system32 / name)
        subprocess.run(
            [
                "wine",
                "reg",
                "add",
                r"HKCU\Software\Wine\DllOverrides",
                "/v",
                name[:-4],
                "/t",
                "REG_SZ",
                "/d",
                "native",
                "/f",
            ],
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )
    print("Runtime ready. Run doctor, then probe --smoke.")


def default_data():
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    return base / "vts-nvidia-linux"


def default_config():
    base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "vts-nvidia-linux"
