"""Apply the fixed relief transport and equally informed donor-calibrated controls."""

from functools import lru_cache
import json
from unittest.mock import patch

import numpy as np
from pyproj import Geod, Transformer
from scipy import ndimage

from hls_v6_bioscape_terrain_transfer import relief
from hls_v6_bioscape_observables import incidence
from hls_v6_pareto_case import asset
import hls_v6_landsat8_c1_prospective_scoring as legacy


P = legacy.previous
R = legacy.radiometry
PRIMARY = "illumination_rebased_area_pan_calibration"
OFFICIAL_RATIO = "official_with_direct_illumination_ratio"
POST_RATIO = "matched_area_with_postfit_illumination_ratio"
RIDGE_RATIO = "ordinary_pan_swir_ridge_with_postfit_illumination_ratio"
COV_RATIO = "covariance_control_with_postfit_illumination_ratio"
SCS_C = "donor_scs_correction_transported_to_actual_l30_illumination"
C_CORRECTION = "donor_c_correction_transported_to_actual_l30_illumination"
ER = "donor_empirical_rotation_to_l30_illumination"
RIDGE = "same_input_donor_ridge_pan_swir_dem_solar_bandwise_gain"
NEW_CONTROLS = (OFFICIAL_RATIO,POST_RATIO,RIDGE_RATIO,COV_RATIO,SCS_C,C_CORRECTION,ER,RIDGE)
STEEP_DEG = 20.


def geometry(case, surface, frame):
    slope, grid_aspect = relief(surface,frame)
    # The original SAA uses true north. The elevation derivative uses grid north.
    height,width = frame[0]
    rr,cc = np.indices((height,width),dtype=float)
    x,y = frame[1]*(cc+.5,rr+.5)
    conversion = Transformer.from_crs(frame[2],4326,always_xy=True)
    p = conversion.transform(x,y)
    q = conversion.transform(x,y+5.)
    grid_bearing, _, _ = Geod(ellps="WGS84").inv(*p,*q)
    aspect = (grid_aspect+grid_bearing)%360.
    sun = {}
    for platform in ("l","s"):
        fields = {}
        for band in ("SZA","SAA"):
            values, grid = asset(case["layers"],platform,band)
            if grid != frame:
                raise ValueError("Original solar fields differ from the scored HLS grid")
            fields[band] = .01*values
        zenith,azimuth = fields["SZA"],fields["SAA"]
        horizontal = np.cos(np.deg2rad(zenith))
        incident = incidence(zenith,azimuth,slope,aspect)
        sun[platform] = incident,horizontal
    valid = np.isfinite(slope+aspect) & (slope<=50.)
    for incident,horizontal in sun.values():
        valid &= (horizontal>0.) & (incident>.35*horizontal)
    sl,hl = sun["l"]
    ss,hs = sun["s"]
    ratio = np.divide(sl*hs,ss*hl,out=np.ones_like(slope),where=valid)
    return {"slope":slope,"s":sun["s"],"l":sun["l"],"valid":valid,"ratio":ratio}


def fit_incidence(cosine, spectra, weights):
    x = np.asarray(cosine)
    med = np.average(x,weights=weights)
    y = np.average(spectra,axis=0,weights=weights)
    variance = np.average((x-med)**2,weights=weights)
    if variance<1e-6:
        return np.zeros(spectra.shape[1]),y
    slope = np.average((x-med)[:,None]*(spectra-y),axis=0,weights=weights)/variance
    return slope,y-slope*med


def established_terrain(raw, truth, d, ties, weights, on):
    si,sh = d["s"]
    li,lh = d["l"]
    ok = d["valid"]
    base = raw[on]
    default = {k:base.copy() for k in (C_CORRECTION,SCS_C,ER)}
    active = ok[ties]
    if active.sum()<8:
        return default
    beta_s,alpha_s = fit_incidence(si[ties][active],raw[ties][active],weights[active])
    beta_l,alpha_l = fit_incidence(li[ties][active],truth[ties][active],weights[active])
    direct = ok[on,None]
    er = base + (sh[on]-si[on])[:,None]*beta_s + (li[on]-lh[on])[:,None]*beta_l
    default[ER] = np.where(direct,er,base)
    t = np.cos(np.deg2rad(d["slope"][on]))
    for label,angle in ((C_CORRECTION,np.ones_like(t)),(SCS_C,t)):
        real = (beta_s>1e-7)&(beta_l>1e-7)
        # Use the product of the two published C factors on the common receiver.
        a_s = si[on,None]*beta_s+alpha_s
        b_s = (sh[on]*angle)[:,None]*beta_s+alpha_s
        a_l = li[on,None]*beta_l+alpha_l
        b_l = (lh[on]*angle)[:,None]*beta_l+alpha_l
        usable = direct & real & (a_s>.0001) & (b_s>.0001) & (a_l>.0001) & (b_l>.0001)
        value = np.divide(b_s*a_l, a_s*b_l, out=np.ones_like(base), where=usable)
        default[label] = base*value
    return default


def donor_ridge(training, response, weights, groups, delivered):
    has = np.isfinite(training).all(axis=1)&np.isfinite(response).all(axis=1)
    keep = np.isfinite(delivered).all(axis=1)
    predicted = np.zeros((len(delivered),response.shape[1]))
    if has.sum()<12 or not keep.any():
        return predicted

    def fit(train,test,penalty):
        x,y,w = training[train],response[train],weights[train]
        mean = np.average(x,axis=0,weights=w)
        offset = np.average(y,axis=0,weights=w)
        sd = np.maximum(np.sqrt(np.average((x-mean)**2,axis=0,weights=w)),1e-6)
        xx = (x-mean)/sd
        root = np.sqrt(w)[:,None]
        extra = np.sqrt(penalty*w.sum())*np.eye(x.shape[1])
        coefficients = np.linalg.lstsq(np.vstack((xx*root,extra)),
                            np.vstack(((y-offset)*root,np.zeros((extra.shape[0],y.shape[1])))),rcond=None)[0]
        return (np.clip(test,x.min(axis=0),x.max(axis=0))-mean)/sd @ coefficients

    scores = []
    for penalty in (.01,.1,1.,10.):
        errors = []
        for part in range(4):
            train,test = has&(groups!=part),has&(groups==part)
            if test.any() and train.sum()>=8:
                val = fit(train,training[test],penalty)
                residual = response[test]-np.average(response[train],axis=0,weights=weights[train])-val
                errors.append(float(np.average(abs(residual).mean(axis=1),weights=weights[test])))
        if errors:
            scores.append((sum(errors)/len(errors),penalty))
    if scores:
        predicted[keep] = fit(has,delivered[keep],min(scores)[1])
    return predicted


class Bands(P.temporal.PixelMetrics):
    def __init__(self, prediction, truth):
        super().__init__(prediction,truth)
        self.bands = np.clip(prediction,.00005,1.)


def augmented(case, aligned, spectra, identity, plan, surface, capture):
    legacy_plan = plan | {"candidate":plan["legacy_candidate"],"strongest_same_information_controls":plan["legacy_controls"]}
    row = legacy.evaluate(case,aligned,spectra,identity,legacy_plan)
    if not row["overlap_folds"]:
        return row
    _,truth,frame,_,_,full,*_ = P.area.prepare_transfer(case,aligned["directions"])
    if legacy.scales.MATCHED in row["alternative_displacement_fallbacks"]:
        directions = aligned["directions"]
    else:
        directions = aligned["independent_directions"][P.geometry.physical.DEGRADED]
    prepared = P.area.prepare_transfer(case,directions)
    raw, zero = prepared[0],prepared[3]
    d = geometry(case,surface,frame)
    ratio = d["ratio"]
    shortwave = R.shortwave(case,frame)
    measured, expected = R.pan.synchronized_pan(case,frame,aligned["pan"],aligned["green"],directions)
    yy,xx = np.indices(frame[0]); part = 2*(yy>=frame[0][0]//2)+(xx>=frame[0][1]//2)
    clipped = 0
    for fold in row["overlap_folds"]:
        q = fold["quadrant"]
        group = part==q
        out = full & group
        outside = full & (ndimage.distance_transform_edt(~group,sampling=30.)>=600.)
        possible = R.transfer.thin(outside,8)
        chosen = R.transfer.space_filling_indices(possible,32)
        ties = tuple(a[chosen] for a in possible)
        weight = 1./(1.+(((zero[ties]-raw[ties])/[.003,.010])**2).mean(axis=1))
        if int(out.sum()) != fold["n"] or len(chosen)!=32:
            raise AssertionError("The terrain methods require exactly the frozen recipients and 32 legacy donors")
        scores = fold["limited_donor_scores"]["32"]
        previous = scores[legacy.scales.MATCHED].bands
        normalized = truth[ties]/ratio[ties][:,None]
        matched,log_error,donor_groups = R.donor_predictions(prepared,q,ties,weight,truth[ties],out)
        corrected = R.donor_predictions(prepared,q,ties,weight,normalized,out)[0]*ratio[out,None]
        flow,_,_ = R.observations(measured,expected[q//2],shortwave,directions[q//2]["measurement_shift_row_col_metres"],frame,outside,out)
        features = np.stack((flow[R.PAN_ONLY],flow[R.SWIR_ONLY],np.log(ratio),d["s"][0],d["l"][0],np.deg2rad(d["slope"])),axis=-1)
        ordinary = matched*np.exp(donor_ridge(features[ties],log_error,weight,donor_groups,features[out]))
        prospective = {PRIMARY:corrected, OFFICIAL_RATIO:raw[out]*ratio[out,None], POST_RATIO:previous*ratio[out,None],
                       RIDGE_RATIO:scores[R.RIDGE_SPECTRAL].bands*ratio[out,None],
                       COV_RATIO:scores[R.COVARIANCE_WEIGHTED].bands*ratio[out,None], RIDGE:ordinary}
        prospective |= established_terrain(raw,truth,d,ties,weight,out)
        clipped += int(np.count_nonzero((corrected<.00005)|(corrected>1.)))
        scores.update({k:Bands(values,truth[out]) for k,values in prospective.items()})
        steep = d["valid"][out] & (d["slope"][out]>=STEEP_DEG)
        fold["steep_eligible_pixels"] = int(steep.sum())
        if steep.any():
            exposed = {k:scores[k].bands[steep] for k in ("official",plan["candidate"],*plan["strongest_same_information_controls"])}
            fold["steep_scores"] = {k:dict(Bands(v,truth[out][steep])) for k,v in exposed.items()}
        if capture is not None:
            capture.append((frame,out,{k:scores[k].bands for k in ("official",PRIMARY,legacy.scales.MATCHED,RIDGE,OFFICIAL_RATIO)},truth[out],ratio,d["slope"]))
    row["terrain_transport"] = {"n_finite_physical_terrain_receivers":int((full & d["valid"]).sum()),
                                "ratio_quantiles_on_receivers":np.percentile(ratio[full],[5,50,95]).tolist(),
                                "candidate_bands_outside_0_to_1_prior_to_clip":clipped,
                                "dem_sha256":surface["sha256"]}
    return row


def issue(case, offsets, qa, spectra, plan, surface, capture=None):
    original = P.area.prepare_transfer

    @lru_cache(maxsize=10)
    def prepared(directions):
        return original(case,json.loads(directions))

    def reuse(c, directions):
        return prepared(json.dumps(directions,sort_keys=True)) if c is case else original(c,directions)

    def scorer(record,align,ref,identity,declared):
        return augmented(record,align,ref,identity,declared,surface,capture)

    with patch.object(P.temporal,"PixelMetrics",Bands),patch.object(P.area,"prepare_transfer",reuse):
        return legacy.issue(case,offsets,qa,spectra,plan,evaluator=scorer)
