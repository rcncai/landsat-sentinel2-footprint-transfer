"""Describe matched and operational alternatives, attach measurements to each definition."""
import pandas as pd
from preregister import F
D=F/'release_tables'
DESCRIPTIONS=[
('HLS','Reference','Operational HLS reflectance and common lattice','S30 and product QA','0','Local Landsat calibration and same-scene native texture are additional inputs to the experimental methods.'),
('A','B/D','Area transfer with unshifted native and legacy companion displacement','Native MSI, PAN and S30','32','Tests whether moving the two branches together adds value.'),
('G15','B','Same matched-budget estimator driven by direct 15 m PAN','Same native optical inputs','32','Fine-scale edge influences can enter the measured displacement.'),
('G1','B','Conventional 30 m visible registration','Same data eligibility; visible shift used','32','Tests a conventional receiving-scale shift in the full B transfer.'),
('G2','B','Average of independently measured 30 m visible and SWIR1 shifts','Same data eligibility; SWIR1 and visible shift','32','Tests joint registration in the full B transfer.'),
('R','E','Cross-fitted bandwise ridge applied to B','Same source and donor pool','32','Band-specific corrections may be preferable for metrics other than NIRv.'),
('local_affine','E','Ordinary separate band gains and offsets','HLS bands available to all compared methods','32','Cheaper calibration benchmark without native-channel predictors.'),
('median_offset','E','Median local paired offset','HLS bands available to all compared methods','32','Captures a local bias with a simpler fit.'),
('no_B08_detail','A','Unsharpened narrow NIR integrated on the same shifted WRS support','Same geometry and donors; B08 redistribution disabled','32','Isolates within-parent detail in a matched reduced configuration.'),
('bilinear','C','Bilinear interpolation from native predictions onto WRS','Same inputs, shift and transfer','32','Interpolates point samples before the common cubic HLS projection.'),
('cubic','C','Cubic interpolation onto WRS','Same inputs, shift and transfer','32','A smooth interpolation alternative sharing the final reprojection.'),
('native_only','F','Use the calibrated native branch alone','Same native observations','32','Measures the incremental contribution of the companion.'),
('companion_only','F','Use only calibrated displaced S30 companion','Same geometry and training labels','32','Tests eliminating native footprint predictions; the measured shift is retained.'),
('no_donor_fit','E','Average the two uncalibrated input branches','Same raw observations and receiving masks','0','Measures local calibration value with source geometry held fixed.'),
('B','D','Add direct and reconstructed B8A as distinct ratio inputs','Same acquisition and held-out labels','32','Tests whether the second ratio input pays for its extra fitting.'),
('ratio_only','D','Change only the ratio inputs on the A displacement path','Same raw observations','32','Crossed with path-only, A and B to measure interactions.'),
('reduced_visible30','B','Replace only reduced-transfer displacement with visible-30 estimate','Same data and complete exact donors','32','One-at-a-time geometry substitution under the reduced fit.'),
('reduced_swir_visible','B','Replace only displacement with visible/SWIR1 mean','Same data and complete exact donors','32','Joint geometry without changing the reduced ratio fit.'),
('reduced_pan15','B','Replace only displacement with the direct 15 m estimate','Same native observations and held-out rows','32','Separates direct-PAN sampling from ratio-input differences.'),
('reduced_HP','A','Add measured B08 residual to parent B8A','Same B08/B8A observations and exact donors','32','Mean-preserving additive high-pass detail, with reduced transfer fixed.'),
('reduced_local_regression','A','Estimate coarse local slope and inject B08 residual','Same B08/B8A observations and exact donors','32','Parent-conserving regression using the same single acquisition.'),
('visible_local_regression','A/B','Use visible-30 shift plus local detail regression','Same observations and exact donors','32','Tests an interchangeable detail and geometry combination.'),
('parent_SFIM_transfer','A','Independently implement parent-matched smoothing-filter intensity modulation inside the frozen transfer','Same B08/B8A samples, shifts and exact donors','32','Tests full product reproduction by a mature implementation of the optical stage.'),
('ordinary_stack_area','A/B/C/D/E/F','Parent-matched SFIM, visible 30 m registration, area averaging and local bandwise ridge on the two native estimates, companion and HLS','Same raw observations and exact donors','32','The penalty is chosen by leave-one-donor-out error. One linear fit issues the output; the reference is the mean of the two input branches.'),
('ordinary_stack_cubic','A/B/C/D/E/F','Same conventional processing chain with cubic WRS interpolation','Same raw observations and exact donors','32','End-to-end conventional alternative with no specialised ratio calibration.'),
]
def main():
    c=pd.concat([pd.read_csv(D/'FINAL_RESULTS.csv'),pd.read_csv(F/'strong/additional_control_contrasts.csv'),pd.read_csv(F/'strong/parent_SFIM_contrasts.csv')])
    timing=pd.read_csv(F/'strong/compute_cost.csv').groupby('method').seconds.median()
    rows=[]
    for name,component,purpose,inputs,labels,interpret in DESCRIPTIONS:
        for cohort in ('development','frozen_external','combined'):
            s=c[(c.cohort==cohort)&(c.tested=='path_only')&(c.control==name)]
            if s.empty:continue
            r=s.iloc[0]
            rows.append(dict(method=name,component=component,cohort=cohort,role_and_capability=purpose,inputs_used=inputs,paired_L30_labels=int(labels),interpretation=interpret,
                             control_MAE=r.control_date,selected_MAE=r.test_date,equal_region_gain=r.gain,lower=r.lo,upper=r.hi,classification=r['criterion_0.0002'],
                             median_fit_predict_seconds_on_reference_subsample=timing.get(name,float('nan'))))
    pd.DataFrame(rows).to_csv(D/'ALTERNATIVE_METHODS.csv',index=False)
if __name__=='__main__':main()
