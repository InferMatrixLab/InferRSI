# Install a verified integration bundle

Choose a profile for CPython 3.11 on Linux x86-64. The core wheel still
supports Python 3.10+ and needs neither simulator nor evaluator. Nothing
installs at runtime.

| Profile | Contents | What you can do |
| --- | --- | --- |
| `base` | InferRSI and PyYAML | [Import a MindIE diagnosis](mindie-diagnosis.md) and [verify an existing CPU receipt](corsi-evaluation.md#verify-after-losing-stdout) offline |
| `corsi` | Base and pinned CO-RSI with its locked dependencies | Also [evaluate a CPU answer](corsi-evaluation.md) |
| `mindie` | Base, MindIE-Agent and packaging | Also run the simulator yourself |
| `both` | Both integrations and their dependencies | Evaluate and run the simulator in one environment |

## User installation

Get the wheel directory and its hash-locked requirements from a trusted
producer through an authenticated channel. Set `BUNDLE` to its absolute path.
Run in an empty directory with Python 3.11 and pip 22.2 or newer. Set `profile` to
one of the four names above before running the block.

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

### Base and MindIE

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

### Add CO-RSI and the combined profile

Continue in the same build shell with `uv 0.14.0`. Use the exact
[CO-RSI revision](https://github.com/openJiuwen-ai/co-rsi/tree/2b6556770586e130d79762999679bf1f0e49e21b)
and its committed `uv.lock`. Export production requirements with hashes,
including PyYAML and packaging. The tested Linux profile selects 172
dependency wheels. Review upstream and transitive sources before delivery.

The CO-RSI export supplies `packaging==26.3` for both `corsi` and `both`,
matching `mindie`. Only the MindIE-Agent wheel is added to form `both`.
If the CO-RSI wheel digest differs, investigate the build inputs and
compression as above. Keep the trusted, tested wheel or stop the build.

```sh
cd "$work"
rev=2b6556770586e130d79762999679bf1f0e49e21b
git init -q co
git -C co fetch --depth=1 https://github.com/openJiuwen-ai/co-rsi.git "$rev"
test "$(git -C co rev-parse FETCH_HEAD)" = "$rev"
git -C co archive --format=tar --output="$work/co.tar" "$rev"
mkdir sourcec
tar -xf co.tar -C sourcec
printf '%s\n' "$rev" > corsi.rev
echo '06e42c04117351bfdb9ed1f181c3940b9c1248d5bff28f1ebabfa96eada59f32  sourcec/uv.lock' | sha256sum -c -
SOURCE_DATE_EPOCH=$(git -C co show -s --format=%ct "$rev") \
    python -Bm build --no-isolation --wheel --outdir "$bundle" sourcec
uv export --directory sourcec --offline --frozen --no-default-groups \
    --no-emit-project --no-editable --format requirements-txt --no-header \
    --no-annotate --output-file "$work/sourcec/corsi.txt" > /dev/null
python -Im pip download --only-binary=:all: --require-hashes \
    -r sourcec/corsi.txt -d "$bundle"
cd "$bundle"
digest=13b598b51fcfd4721c3ca27122a11fef0080c72c39c6181f916a9b6d188de499
echo "$digest  corsi-0.0.1-py3-none-any.whl" | sha256sum -c -
grep '^inferrsi==' base.txt > corsi.txt
printf 'corsi==0.0.1 --hash=sha256:%s\n' "$digest" >> corsi.txt
cat "$work/sourcec/corsi.txt" >> corsi.txt
cp corsi.txt both.txt
grep '^mindie_agent==' mindie.txt >> both.txt
```

Test each shipped manifest with the user installation in a separate clean
environment. Retain the installation report and check `pip check`. The
evaluator checks the installed CO-RSI module location, version and package
contents before creating state and again inside grading. A changed source
revision requires review of the locked files, wheel and installed contents
together. Verification of existing records requires only the base profile.
