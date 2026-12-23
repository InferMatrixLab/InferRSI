# Install a verified integration bundle

Start with **base** for an [offline MindIE diagnosis](mindie-diagnosis.md).
Choose **mindie** to also run the simulator yourself. These example bundles
target CPython 3.11 on Linux x86-64. The core wheel still supports Python
3.10+ and needs neither simulator nor evaluator. Nothing installs at runtime.

## User installation

Get the wheel directory and its hash-locked requirements from a trusted
producer through an authenticated channel. Set `BUNDLE` to its absolute path.
Run in an empty directory with Python 3.11 and pip 22.2 or newer. For a fresh
prediction change `profile=base` to `profile=mindie` before running the block.

```sh
set -eu
unset PYTHONPATH
: "${BUNDLE:?set BUNDLE to the trusted bundle absolute path}"
profile=base
python3.11 -m venv env
bin="$PWD/env/bin"
"$bin/python" -Im pip install --no-index --only-binary=:all: --find-links "$BUNDLE" \
    --require-hashes -r "$BUNDLE/$profile.txt" --report install.json
"$bin/python" -Im pip check
export PATH="$bin:$PATH"
inferrsi --help
```

Keep `install.json` with your run. On a missing distribution, hash mismatch,
wrong platform or failed `pip check`, stop. Obtain the matching complete
bundle, start in another empty directory and repeat installation. Use a
separate trusted environment for a different profile. Do not substitute
similarly named index packages, an editable install or a program found on PATH.

## Producer recipe

This step belongs to the build host. Use a trusted, clean InferRSI Git checkout
including its tags and a Git supporting `--no-lazy-fetch` (tested with 2.47.3).
You can also rebuild from a previously sealed source distribution. Use a fresh
Linux x86-64 CPython 3.11 build environment and approved build dependencies.
Record their versions and the full source revisions. The example uses
`build==1.6.1`, `setuptools==84.2.1`, `setuptools-scm==10.3.4`, `PyYAML==6.0.3`,
`hatchling==1.33.0` and `packaging==26.4`. Keep all output outside the checkout.

```sh
set -eu
unset PYTHONPATH
git --no-lazy-fetch --version
test -z "$(git status --porcelain)"
work=$(mktemp -d)
bundle="$work/wheels"
mkdir "$bundle" "$work/source"
git rev-parse HEAD > "$work/inferrsi.rev"
python -Im pip freeze --all > "$work/builder.txt"
python -Bm build --no-isolation --outdir "$work/dist"
cp "$work"/dist/inferrsi-*.whl "$bundle/"
cd "$work"
python -Im pip download --only-binary=:all: --no-deps -d "$bundle" PyYAML==6.0.3 packaging==26.3

revision=63a266c0085edbd0126b95924413f566fcf15371
git init -q mindie
git -C mindie fetch --depth=1 https://gitcode.com/Ascend/MindIE-Agent.git "$revision"
test "$(git -C mindie rev-parse FETCH_HEAD)" = "$revision"
git -C mindie archive --format=tar --output="$work/mindie.tar" "$revision"
tar -xf mindie.tar -C source
SOURCE_DATE_EPOCH=$(git -C mindie show -s --format=%ct "$revision") \
    python -Bm build --no-isolation --wheel --outdir "$bundle" source
printf '%s\n' "$revision" > mindie.rev
```

Review the sources and compare the wheel hashes to your trusted build inputs
**before** distributing either profile. A revision, a version and a locally
generated checksum cannot establish origin by themselves. This recipe checks
the known [MindIE-Agent revision](https://gitcode.com/Ascend/MindIE-Agent/tree/63a266c0085edbd0126b95924413f566fcf15371)
and Linux dependency wheels. Wheel compression can vary by build host. These
hashes are for CPython 3.11.2 on Debian x86-64. Investigate differences before
use. Keep the tested wheel if you cannot reproduce the archive.

```sh
cd "$bundle"
python -I - <<'PY'
from hashlib import sha256
from pathlib import Path

expected = {
    "pyyaml": "b8bb0864c5a28024fac8a632c443c87c5aa6f215c0b126c449ae1a150412f31d",
    "packaging": "d7193f7c8e4e93f444fde0262bf90af30e16fa0ad0ad44cb553c87339b23cd1c",
    "mindie_agent": "bfca20a2a9140f9479ff7239dca80adb4ed0faa562cf62f12ae0b8da00d1705d",
}
def requirement(name):
    wheel, = Path().glob(name + "-*.whl")
    version = wheel.name.split("-")[1]
    digest = sha256(wheel.read_bytes()).hexdigest()
    if name in expected and digest != expected[name]:
        raise SystemExit(f"unexpected {wheel}")
    return f"{name}=={version} --hash=sha256:{digest}\n"

base = requirement("inferrsi") + requirement("pyyaml")
Path("base.txt").write_text(base)
Path("mindie.txt").write_text(base + requirement("mindie_agent") + requirement("packaging"))
PY
```

Keep the sdist, builder inventory and revision files with the build evidence.
Deliver `wheels/` and its authenticated manifests subject to applicable licenses.
A base-only delivery needs just the two wheels named by `base.txt` and that file.
