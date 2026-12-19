"""Frozen, non-statistical output gates before the selected-target VBench check.

The appearance check is a spatial RGB-histogram proxy, not a semantic style
classifier. Numeric bars are explicit task inputs. Pixel acceptance requires
every selected request and frame to pass, after all defect checks.
"""

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from inferrsi.benchmark.artifacts import sha256, write_json
from inferrsi.benchmark.validators import video

VERSION = "video-output-gates-v1"


@dataclass(frozen=True)
class OutputGates:
    min_psnr_db: float
    min_ssim: float
    min_sharpness_ratio: float
    max_style_distance: float
    output_dtype: str
    black_level: float = 0.0

    def __post_init__(self):
        numbers = (self.min_psnr_db, self.min_ssim, self.min_sharpness_ratio,
                   self.max_style_distance, self.black_level)
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in numbers):
            raise ValueError("Output gate bounds must be finite task inputs")
        if (self.min_psnr_db < 0 or not 0 <= self.min_ssim <= 1
                or self.min_sharpness_ratio < 0 or not 0 <= self.max_style_distance <= 1
                or not 0 <= self.black_level <= 255):
            raise ValueError("Invalid output gate range")
        if self.output_dtype not in ("uint8", "float16", "float32", "float64"):
            raise ValueError("Declare the pre-encoding output dtype")


def observe_output(frames):
    """Generator adapters call this on actual RGB frames BEFORE encoding/casting.

    Encoded uint8 videos cannot reveal NaNs that were lost during conversion.
    The frozen generator must retain this observation in its execution result.
    """
    import numpy as np

    array = np.asarray(frames)
    return {"version": VERSION, "shape": list(array.shape), "dtype": str(array.dtype),
            "nonfinite_count": int(array.size - np.count_nonzero(np.isfinite(array)))}


def observation_errors(observation, contract, gates):
    if not isinstance(observation, dict) or set(observation) != {
            "version", "shape", "dtype", "nonfinite_count"}:
        raise ValueError("Generator must report observe_output(actual_pre_encoding_frames)")
    if observation["version"] != VERSION:
        raise ValueError("Unsupported output observation version")
    count = observation["nonfinite_count"]
    shape = observation["shape"]
    if (type(count) is not int or count < 0 or not isinstance(shape, list)
            or not shape or any(type(x) is not int or x <= 0 for x in shape)
            or count > math.prod(shape)):
        raise ValueError("Malformed output observation")
    return [name for name, invalid in (
        ("nonfinite_output", count != 0),
        ("output_shape", shape != [contract.frames, contract.height, contract.width, 3]),
        ("output_dtype", observation["dtype"] != gates.output_dtype),
    ) if invalid]


def load_rgb(path, contract):
    """Decode all RGB frames without rotation or implicit resizing."""
    import numpy as np

    path = Path(path)
    streams = json.loads(video._run([
        "ffprobe", "-v", "error", "-select_streams", "v", "-count_frames",
        "-show_streams", "-of", "json", str(path),
    ]))["streams"]
    if len(streams) != 1:
        raise ValueError("Exactly one video stream is required")
    stream = streams[0]
    shape = (int(stream["nb_read_frames"]), stream["height"], stream["width"], 3)
    if (shape != (contract.frames, contract.height, contract.width, 3)
            or video._rate(stream["avg_frame_rate"]) != video._rate(contract.fps)
            or any(str(x.get("side_data_type", "")).replace(" ", "").lower()
                   == "displaymatrix" for x in stream.get("side_data_list", []))):
        raise ValueError("Encoded output violates the frozen media contract")
    raw = video._run(["ffmpeg", "-nostdin", "-v", "error", "-noautorotate", "-i", str(path),
                      "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    if len(raw) != math.prod(shape):
        raise ValueError("Decoded RGB size differs from the probed media")
    return np.frombuffer(raw, dtype=np.uint8).reshape(shape)


def _sharpness(rgb):
    import numpy as np

    # RGB is uint8. Sum exactly before taking the same float64 mean.
    total = np.add(rgb[:, :, 0], rgb[:, :, 1], dtype=np.uint16)
    total += rgb[:, :, 2]
    gray = total / 3
    padded = np.pad(gray, 1, mode="edge")
    laplacian = (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2]
                 + padded[1:-1, 2:] - 4 * gray)
    return float(laplacian.var())


def _style_distance(reference, candidate):
    """Normalized RGB Wasserstein distance in a fixed 2x2 spatial grid.

    Per-channel CDF distances avoid discontinuities at quantization-bin edges.
    This measures palette/layout drift, not every possible semantic style change.
    """
    import numpy as np

    distances = []
    # Match array_split on odd sizes without forming two full RGB copies.
    h, w = ((size + 1) // 2 for size in reference.shape[:2])
    for ys in (slice(None, h), slice(h, None)):
        for xs in (slice(None, w), slice(w, None)):
            for channel in range(3):
                regions = (image[ys, xs, channel] for image in (reference, candidate))
                p, q = (np.bincount(region.ravel(), minlength=256) / region.size
                        for region in regions)
                distances.append(float(np.abs(np.cumsum(p) - np.cumsum(q)).sum() / 255))
    return max(distances)


def measure_pair(reference, candidate, gates):
    import numpy as np
    from skimage.metrics import structural_similarity

    if (reference.dtype != np.uint8 or reference.ndim != 4 or reference.shape[-1] != 3
            or candidate.dtype != np.uint8 or candidate.shape != reference.shape
            or min(reference.shape[1:3]) < 7):
        raise ValueError("Screening requires matched uint8 RGB videos, at least 7x7")
    frames = []
    for index, (left, right) in enumerate(zip(reference, candidate)):
        ref_sharp = _sharpness(left)
        if reference is candidate:
            # Baseline self-checks still need every frame's black and flat-reference state.
            psnr, ssim, style, cand_sharp = "inf", 1.0, 0.0, ref_sharp
        else:
            difference = np.subtract(left, right, dtype=np.float64)
            np.square(difference, out=difference)
            mse = float(np.mean(difference))
            psnr = "inf" if mse == 0 else 10 * math.log10(255 ** 2 / mse)
            ssim = float(structural_similarity(left, right, channel_axis=2, data_range=255))
            cand_sharp = _sharpness(right)
            style = _style_distance(left, right)
        # A flat reference cannot establish a relative blur regression.
        sharpness = cand_sharp / ref_sharp if ref_sharp else None
        frames.append({"index": index, "psnr_db": psnr, "ssim": ssim,
                       "sharpness_ratio": sharpness,
                       "style_distance": style,
                       "black": bool(np.max(right) <= gates.black_level)})
    return {"version": VERSION, "frames": frames,
            "black_video": all(frame["black"] for frame in frames)}


def assess_pair(report, gates):
    """Pure assessment; untrusted/missing measurements never produce a PASS."""
    if not isinstance(report, dict) or report.get("version") != VERSION:
        raise ValueError("Invalid output-screen evidence")
    defects = report.get("contract_errors", [])
    if not isinstance(defects, list) or any(not isinstance(x, str) or not x for x in defects):
        raise ValueError("Invalid contract failure evidence")
    if defects:
        return {"verdict": "FAIL", "reason": "output_defect", "defects": defects}
    frames = report.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Missing frame measurements")
    defects = []
    similar = True
    for index, frame in enumerate(frames):
        if (not isinstance(frame, dict) or type(frame.get("index")) is not int
                or frame["index"] != index or "sharpness_ratio" not in frame
                or type(frame.get("black")) is not bool):
            raise ValueError("Missing or unordered frame measurements")
        for name in ("ssim", "style_distance"):
            if type(frame.get(name)) not in (float, int) or not math.isfinite(frame[name]):
                raise ValueError("Nonfinite screen metric")
        if not -1 <= frame["ssim"] <= 1 or not 0 <= frame["style_distance"] <= 1:
            raise ValueError("Screen metric outside its defined range")
        sharpness = frame.get("sharpness_ratio")
        if sharpness is not None and (type(sharpness) not in (float, int)
                                      or not math.isfinite(sharpness) or sharpness < 0):
            raise ValueError("Invalid sharpness ratio")
        psnr = frame.get("psnr_db")
        if psnr != "inf" and (type(psnr) not in (float, int) or not math.isfinite(psnr)):
            raise ValueError("Invalid PSNR")
        if sharpness is not None and sharpness < gates.min_sharpness_ratio:
            defects.append("blurred_frame:" + str(index))
        if frame["style_distance"] > gates.max_style_distance:
            defects.append("appearance_shift_frame:" + str(index))
        similar &= (psnr == "inf" or psnr >= gates.min_psnr_db) and frame["ssim"] >= gates.min_ssim
    black = all(frame["black"] for frame in frames)
    if type(report.get("black_video")) is not bool or report["black_video"] != black:
        raise ValueError("Black-video summary disagrees with frame evidence")
    if black:
        defects.append("black_video")
    return {"verdict": "FAIL" if defects else "PASS" if similar else "CONTINUE",
            "reason": "output_defect" if defects else "pixel_similarity" if similar else
                      "requires_vbench", "defects": defects}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "reference", "candidate", "reference-result", "candidate-result",
                 "result"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    from inferrsi.benchmark.validators import vbench_context

    vbench_context.block_implicit_downloads()
    plan = json.loads((args.protocol / "quality.json").read_text(encoding="utf-8"))
    gates, contract = OutputGates(**plan["output_gates"]), video.MediaContract(
        **plan["media_contract"])
    observations = [json.loads(path.read_text(encoding="utf-8")).get("output_observation")
                    for path in (args.reference_result, args.candidate_result)]
    if observation_errors(observations[0], contract, gates):
        raise ValueError("Baseline pre-encoding output violates its contract")
    errors = observation_errors(observations[1], contract, gates)
    # A bad dtype/shape/NaN is already conclusive; no decoder can repair it.
    if errors:
        report = {"version": VERSION, "contract_errors": errors, "frames": [],
                  "black_video": False}
    else:
        reference = load_rgb(args.reference, contract)
        try:
            candidate = (reference if str(args.reference) == str(args.candidate)
                         else load_rgb(args.candidate, contract))
        except ValueError as error:
            report = {"version": VERSION, "contract_errors": [str(error)],
                      "frames": [], "black_video": False}
        else:
            report = measure_pair(reference, candidate, gates)
    write_json(args.result, {**report, "reference_sha256": sha256(args.reference),
                             "candidate_sha256": (sha256(args.candidate)
                                                  if args.candidate.is_file() else None),
                             "gates": asdict(gates), "output_observations": observations})


if __name__ == "__main__":
    main()
