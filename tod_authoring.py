"""Bind a TOD selection to an exact native-grid RFI authoring group."""

from contextlib import ExitStack
from dataclasses import dataclass, replace
import hashlib
from pathlib import Path

import numpy as np

from crafts_tod_mask import (EXPECTED_BEAMS, AutoMaskDirectories, TodGroup, discover_groups,
                             load_mask_document, mask_path, parse_tod_filename)
from tod_inspector import Product

TAIL = {"T": "_T", "SWR": "_T_swr", "BPR": "_T_swr_bpr"}
SUBDIR = {"T": "", "SWR": "post_swr", "BPR": "post_bpr"}


@dataclass
class Stripe:
    groups: list
    default: Path
    auto: AutoMaskDirectories
    selected: dict

    @classmethod
    def create(cls, input_dir, default, one, sat, root):
        default = Path(default).resolve()
        default.relative_to(root)
        groups = discover_groups(input_dir)
        if not groups:
            raise FileNotFoundError(f"No *_T.fits groups found under {input_dir}")
        return cls(groups, default, AutoMaskDirectories(one, sat), {})

    def directory(self, stage):
        if stage == "T":
            return self.selected.get("T", self.default)
        return self.selected.get(stage, self.stage_root(stage))

    def stage_root(self, stage):
        base = self.directory("T") / SUBDIR[stage]
        if base.is_symlink() or base.resolve() != base:
            raise ValueError(f"标注目录不可通过符号链接重定向 {base}")
        return base

    def native(self, group):
        return next(g for g in self.groups if (g.scan_name, g.window, g.serial) ==
                    (group.scan_name, group.window, group.serial))


def at_stage(native, stage, directory):
    if stage == "T":
        return native
    tail = TAIL[stage]
    return TodGroup(native.scan_name, native.serial, native.window, tail, tuple(
        replace(item, path=directory / (item.path.stem + tail[2:] + ".fits"),
                tail=tail, native_path=item.path) for item in native.files), stage)


def stage_identity(group):
    if group.stage == "T":
        return ""
    digest = hashlib.sha256()
    for item in group.files:
        for path in (item.path, item.native_path):
            st = path.stat()
            digest.update(repr((str(path.resolve()), st.st_size, st.st_mtime_ns)).encode())
    return digest.hexdigest()


def validate_stage(group, viewer):
    """Validate each beam before using its T-grid automatic masks or authoring layers."""
    if group.stage == "T":
        return ""
    identity = stage_identity(group)
    for item in group.files:
        with ExitStack() as stack:
            p = Product(viewer.checked(item.path), stack)
            native = Product(viewer.checked(item.native_path), stack)
            if (native.stage != "T" or p.stage != group.stage
                    or p.h[0].header.get("SRCBASE") != item.native_path.name
                    or (p.beam and p.beam != item.beam)
                    or (native.beam and native.beam != item.beam)):
                raise ValueError(f"{item.beam} 的 {group.stage} 阶段或原始 T 来源不匹配")
            if (p.unit != "K" or p.unit != native.unit or p.frame != native.frame
                    or not np.array_equal(p.freq, native.freq)
                    or not np.array_equal(p.time, native.time)):
                raise ValueError(f"{item.beam} 的单位、参考系、频率或 MJD 与 T 不一致，不能标注")
    if identity != stage_identity(group):
        raise ValueError("核对期间输入发生变化，请重新打开")
    return identity


def resolve(stripes, viewer, path, idrifts):
    item = parse_tod_filename(viewer.checked(path))
    if item is None:
        raise ValueError("无法识别观测、beam 和 nfile")
    matches = [(stripe, group) for stripe in stripes for group in stripe.groups
               if (group.scan_name, group.window, group.serial) ==
               (item.scan_name, item.window, item.serial)]
    if len(matches) != 1:
        raise ValueError("当前标注服务未配置唯一对应的原始 T 观测组")
    stripe, native = matches[0]
    if len(set(native.beams)) != len(native.beams) or set(native.beams) - set(EXPECTED_BEAMS):
        raise ValueError("原始 T 组包含无效或重复 beam")
    with ExitStack() as stack:
        product = Product(item.path, stack)
        stage = product.stage
    if stage not in TAIL or TAIL[stage] != item.tail:
        raise ValueError("仅支持原生网格的 T、SWR、BPR 文件。其他阶段仅供查看，不会跳转到 T 标注")
    group = at_stage(native, stage, item.path.parent)
    source = next((f for f in group.files if f.beam == item.beam), None)
    if source is None or not source.path.samefile(item.path):
        raise ValueError("所选文件不属于该观测阶段")
    if stage == "T":
        groups = stripe.groups
    else:
        # Single-beam authoring works with incomplete observations. Mean still needs M01–M19.
        names = {p.name for p in viewer.checked(item.path.parent, True).iterdir()
                 if p.name.endswith(TAIL[stage] + ".fits")}
        groups = []
        for g in stripe.groups:
            if (g.scan_name, g.window) != (native.scan_name, native.window):
                continue
            candidate = at_stage(g, stage, item.path.parent)
            present = tuple(f for f in candidate.files if f.path.name in names)
            if present and len(set(f.beam for f in present)) == len(present):
                groups.append(replace(candidate, files=present))
        group = next(g for g in groups if g.key == group.key)
    directory = stripe.directory(stage)
    return dict(index=groups.index(group), key=group.key, stage=stage, beam=item.beam,
                serial=group.serial, source=str(source.path.absolute()), idrift=idrifts.get(native.key),
                save_dir=str(directory), save_file=str(mask_path(directory, group)),
                identity=stage_identity(group)), stripe, groups


def beam_identities(group):
    return {f.beam: stage_identity(replace(group, files=(f,))) for f in group.files}


def matches(doc, group):
    if doc.stage_identity == stage_identity(group):
        return True
    if not doc.beam_identities:
        return False
    return all(doc.beam_identities.get(b) in (None,v) for b,v in beam_identities(group).items())


def upstream(stripe, group):
    """Read-only compact regions for display, never merged with the active document."""
    docs, warnings = [], []
    for stage in list(TAIL)[:list(TAIL).index(group.stage)]:
        parent = at_stage(stripe.native(group), stage, group.files[0].path.parent)
        if stage != "T":
            parent = replace(parent, files=tuple(f for f in parent.files if f.path.is_file()))
        path = mask_path(stripe.directory(stage), parent)
        if not path.exists():
            continue
        try:
            if path.is_symlink():
                raise ValueError("不使用符号链接标注")
            doc = load_mask_document(path, parent)
            if not matches(doc,parent):
                raise ValueError("上游来源已改变")
            docs.append(doc)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            warnings.append(f"未叠加 {stage} 标注 · {exc}")
    return docs, warnings
