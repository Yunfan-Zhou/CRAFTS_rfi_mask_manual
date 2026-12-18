"""On-demand native TOD loading and strictly aligned read-only comparisons."""
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import numpy as np
from astropy.io import fits

import tod_authoring as auth
import tod_inspector as inspector
from crafts_tod_mask import (
    REGION_FIELDS, BeamAveragedTod, MaskDocument, SingleBeamTod,
    TodFile, TodGroup, additional_beam_layers, file_digest,
    load_single_beam_tod_with_auto_masks, parse_tod_filename,
)

LABELS = {"one_channel": "OneChannel", "sat1380": "SAT1380",
          "swr_quality": "SWR 拟合 D", "bpr_quality": "BPR 参考", "br_quality": "BR 科学掩膜"}
DEFAULT = {"one_channel", "sat1380", "科学掩膜（全部）"}


def center(data):
    values = []
    for pol in (0, 1):
        sample = data[::max(1, len(data)//400), ::max(1, data.shape[1]//1200), pol]
        finite = sample[np.isfinite(sample)]
        offset = float(np.median(finite)) if finite.size else 0.
        values.append(offset)
        data[:, :, pol] -= offset
    return values


def quality(item, freq, mjd, viewer, *, wanted=None):
    """Read only validated sidecars under configured read roots."""
    shape = (len(mjd), len(freq), 2)
    header = fits.getheader(item.path)
    result = {}
    if header.get('SWRQFILE') and (wanted is None or 'swr_quality' in wanted):
        path = (item.path.parent / header['SWRQFILE']).resolve()
        if not any(r in path.parents for r in viewer.roots):
            raise ValueError('SWR 质量文件在允许目录之外')
        if file_digest(path) != header['SWRQSHA']:
            raise ValueError('SWR 质量文件散列不匹配')
        with np.load(path, allow_pickle=False) as z:
            rows = z['row_mask']
            if (not np.array_equal(z['freq'], freq) or not np.array_equal(z['mjd'], mjd)
                    or not np.array_equal(z['shape'], shape) or rows.shape != (len(mjd),2)
                    or rows.dtype != bool or str(z['source_basename']) != item.native_path.name
                    or str(z['schema']) != header['SWRQVER']
                    or str(z['source_sha256']) != header['SRCSHA']
                    or str(z['algorithm_version']) != header['SWRVER']
                    or str(z['corrected_basename']) != header['SWRQBASE']
                    or np.count_nonzero(rows) != header['SWRQNROW']):
                raise ValueError('SWR 质量文件来源或网格不匹配')
            result['swr_quality'] = np.broadcast_to(rows[:,None,:], shape)
    if item.tail.endswith('_bpr') and (wanted is None or 'bpr_quality' in wanted):
        path = item.path.parent/'bandpass_products'/'masks'/(item.path.stem+'_masks.npz')
        if path.is_file() and any(r in path.resolve().parents for r in viewer.roots):
            with np.load(path, allow_pickle=False) as z:
                mask = z['bpr_science_bad']
                if (mask.shape != shape or mask.dtype != bool or not np.array_equal(z['freq'],freq)
                        or not np.array_equal(z['mjd'],mjd)):
                    raise ValueError('BPR 参考质量网格不匹配')
                result['bpr_quality'] = mask
    return result


def stats_document(doc, parents, enabled):
    """Create a display-only union. Never mutate the author's document."""
    from copy import deepcopy
    result = deepcopy(doc)
    if 'active' not in enabled:
        for layer in result.polarizations:
            for name in REGION_FIELDS:
                setattr(layer, name, [])
        result.beam_polarizations = {}
        result.shared_regions = []
    for parent in parents:
        if parent.stage not in enabled:
            continue
        for dest, src in zip(result.polarizations, parent.polarizations):
            for name in REGION_FIELDS:
                getattr(dest, name).extend(getattr(src, name))
        result.shared_regions.extend(parent.shared_regions)
        for beam, pair in parent.beam_polarizations.items():
            if beam not in result.beam_polarizations:
                result.beam_polarizations[beam] = deepcopy(pair)
            else:
                for dest, src in zip(result.beam_polarizations[beam], pair):
                    for name in REGION_FIELDS:
                        getattr(dest, name).extend(getattr(src, name))
    return result


def combine(single, enabled, visible):
    def union(names):
        result = np.zeros(single.raw.shape, bool)
        for key, mask in single.layers.items():
            if key in names:
                result |= mask
        return result
    single.union_mask = union(enabled)
    single.overlay = single.union_mask if enabled == visible else union(visible)


def metadata(single, prior=None):
    sources = dict(prior or {})
    sources[single.beam] = single.auto_mask_files
    return BeamAveragedTod(single.frequency_mhz, single.mjd, None, None, {}, None,
                           dict.fromkeys(single.layers,1), sources, single.warnings)


def native_single(group, beam, viewer, stripe, args, reference=None):
    item = next(i for i in group.files if i.beam == beam)
    only = replace(group, files=(item,))
    auth.validate_stage(only, viewer)
    single = load_single_beam_tod_with_auto_masks(
        item, stripe.auto, block_records=args.block_records,
        require_all_masks=args.require_all_auto_masks, reference_mjd=reference)
    if group.stage != 'T':
        records = len(single.mjd)
        if reference is not None:
            records = fits.getheader(item.path, 'MJD')['NAXIS1']
        for name in ('swr_quality','bpr_quality'):
            try:
                extra = quality(item,single.frequency_mhz,single.mjd[:records],viewer,wanted={name})
                for k, v in extra.items():
                    single.layers[k] = np.pad(v, ((0,len(single.mjd)-records),(0,0),(0,0))) if len(v)<len(single.mjd) else v
            except (ValueError, KeyError, OSError) as exc:
                single.warnings.append(f'{LABELS[name]} 未加载 · {exc}')
    return single


def linked_native(products):
    # Legacy pre-Doppler HDUs lack SPECSYS. Only compare products proven to
    # share the same calibrated bytes. Do not assign them an invented frame.
    if not all(p.identity and not p.frame and p.stage in auth.TAIL.keys() | {"BR"}
               and not p.masks for p in products):
        return False
    keys = set()
    for p in products:
        if p.stage=="T":
            key = (p.path.name,file_digest(p.path))
        else:
            hdr = p.h[0].header
            key = (hdr.get("SRCBASE"),hdr.get("SRCSHA"))
        if key[0]!=p.identity+"_T.fits" or not key[1] or len(key[1])!=64:
            return False
        keys.add(key)
    return len(keys)==1


def br_layers(viewer,p):
    path = p.path.parent/'baseline_products'/'masks'/(p.path.stem+'_abc_masks.npz')
    if not path.is_file() or not any(r in path.resolve().parents for r in viewer.roots):
        return {}
    with np.load(path,allow_pickle=False) as z:
        if (str(z['input_name'])!=p.path.name or not np.array_equal(z['freq'],p.freq)
                or not np.array_equal(z['mjd'],p.time)):
            raise ValueError('BR mask 来源或坐标不匹配')
        result = {}
        for k,name in [('science_bad_mask','科学掩膜（全部）'),('manual_rfi_science_bad_mask','人工 RFI'),
                       ('satellite_rfi_science_bad_mask','SAT1380'),('one_channel_rfi_science_bad_mask','OneChannel'),
                       ('baseline_fit_guard_bad_mask','BR 拟合保护'),('fit_quality_science_bad_mask','拟合质量'),
                       ('continuum_region_mask','连续谱区域'),('auto_hi_protect_mask','自动 H I 保护')]:
            if k in z:
                v=z[k]
                if v.shape==p.h["FLUX"].shape and v.dtype==bool:
                    result[name]=v
        return result


def siblings(viewer,group):
    item=group.files[0]
    if parse_tod_filename(item.path) is None:
        return [group],0
    result={}
    for p in viewer.checked(item.path.parent, True).iterdir():
        if not p.name.endswith(item.tail+'.fits'):
            continue
        f=parse_tod_filename(p)
        if f and (f.scan_name,f.window,f.tail)==(item.scan_name,item.window,item.tail):
            result.setdefault(f.serial,[]).append(f)
    groups=[replace(group,serial=k,files=tuple(sorted(files,key=lambda f:f.beam)))
            for k,files in sorted(result.items())]
    return groups,next(i for i,g in enumerate(groups) if g.serial==item.serial)


def read_only(viewer, paths, mode, pol):
    """Use the same two native canvases for a pair, or both polarizations of A−B."""
    if mode not in ('solo','stack','diff') or len(paths) != (1 if mode == 'solo' else 2) or pol not in (0,1):
        raise ValueError('无效的对比设置')
    with ExitStack() as stack:
        products = [inspector.Product(viewer.checked(p),stack) for p in paths]
        a = products[0]
        if len(products)==2 and a.path.samefile(products[1].path):
            raise ValueError('请选两个不同的文件')
        native = mode=="diff" and linked_native(products)
        freq = inspector.align(products,mode=="diff" and not native)
        if len(freq)<2 or any(p.unit.upper()!='K' for p in products):
            raise ValueError('主看板要求至少两个频点和 K 单位')
        if len(freq)*len(a.time)*2>80_000_000:
            raise ValueError("超出交互内存预算，请用设置中的分块查看器")
        raw = np.empty((len(a.time),len(freq),2),np.float32)
        flags = {}
        warnings = []
        if native:
            warnings.append("未声明 SPECSYS · 已核对同一原始 T 的 SHA-256 和原生坐标")
        if mode=="solo" and a.stage=="BR":
            try:
                flags.update(br_layers(viewer,a))
            except (KeyError,OSError,ValueError) as exc:
                warnings.append(f"BR 图层未载入 · {exc}")
        for index,p in enumerate(products):
            for start in range(0,len(a.time),32):
                rows = slice(start,start+32)
                for dest in ([index] if mode=='stack' else [0,1]):
                    src = pol if mode=='stack' else dest
                    data = p.read(rows,0,len(freq),src,False)
                    if mode=='diff' and index:
                        raw[rows,:,dest] -= data
                    else:
                        raw[rows,:,dest] = data
                for hdu in p.masks:
                    values = inspector.scaled(p.h[hdu],(rows,slice(p.offset,p.offset+len(freq)),slice(None))).astype(np.int32)
                    for name,(ext,bit) in inspector.layers(p).items():
                        if ext!=hdu:
                            continue
                        if name not in flags:
                            flags[name] = np.zeros(raw.shape,bool)
                        if mode=='stack':
                            flags[name][rows,:,index] = (values[:,:,pol] & bit)!=0
                        else:
                            flags[name][rows] |= (values & bit)!=0
        item = parse_tod_filename(a.path) or TodFile(a.path,a.path.stem,'M01','W','0000','')
        stage = {'solo':a.stage,'stack':'A / B','diff':'A−B'}[mode]
        group = TodGroup(item.scan_name,item.serial,item.window,item.tail,(item,),stage)
        single = SingleBeamTod(item.beam,freq,a.time,raw,None,{},warnings,flags)
        return group, single, [p.info() for p in products]


def effective(doc, beam):
    result = additional_beam_layers(doc,beam)
    for layer, common in zip(result, doc.polarizations):
        for key in REGION_FIELDS:
            setattr(layer,key,sorted(getattr(layer,key)+getattr(common,key), key=repr))
    return result, doc.beam_quality_labels.get(beam,0)


def save_targets(group, current, previous, selected, mean):
    if mean or (current.polarizations != previous.polarizations and
                any(effective(current,b)!=effective(previous,b) for b in set(group.beams)-{selected})):
        return list(group.beams)
    return [b for b in group.beams if b==selected or effective(current,b)!=effective(previous,b)]


DEFAULT_AUTO = ('one_channel','sat1380')


def expanded_layers(group,doc):
    result = {}
    for beam in group.beams:
        pair,_ = effective(doc,beam)
        if any(layer.has_regions for layer in pair):
            result[beam] = pair
    return result
