# K1 checkpoint selection — 2026-11-05

Screened all61 saved checkpoints0–60000 (interval1000) using36 low-speed command combinations, deployment profile, nominal initial state,20s each. Screening sorted by tracking-pass count then mean normalized RMSE with failure penalty10. Top3:11000,29000,55000. Repeated the complete177-point grid, both training/deployment profiles,3 initial states,20s each for these three:3186 finalist trials,5382 new trials total including screening. Prior42k/48k/60k grids remain comparison controls. Same pass thresholds and official preparation as previous studies; see scripts, manifest,screen.jsonl,ranking.json,finalists.jsonl,summary.json.

Deployment profile results:

| checkpoint | low-speed all3 tracking pass /75 | low-speed failures /225 | full-grid failures /531 | full-grid all3 tracking pass /177 |
|---|---:|---:|---:|---:|
|11k|72|0|22|88|
|29k|71|0|36|88|
|42k(previous)|64|0|29|68|
|48k(previous)|61|0|49|81|
|55k|65|0|34|79|
|60k(previous)|43|0|36|54|

11k is the best measured aggregate deployment candidate under this selection procedure, not a proven global optimum. Only the screen's top3 received repeated full-grid tests; the other58 checkpoints were not exhaustively retested. Selection and confirmation use overlapping commands, so this is engineering model selection, not an independent held-out statistical claim.

Important caveat:11k pure +vy0.15 command averages only+0.0018m/s, indicating a leftward deadzone despite high aggregate pass count. Its zero-command yaw drift is-0.0234rad/s, vx0.3->0.236, -vy0.15->-0.159.29k has more balanced lateral response:+vy0.15->+0.093, -vy0.15->-0.141, zero yaw-0.043;55k has vx0.3->0.294, lateral+0.112/-0.084, zero yaw+0.084. Thus no checkpoint solves every requirement.11k is aggregate/survival recommendation;29k deserves side-by-side visual testing for more balanced lateral control,55k for forward-speed accuracy. Do not blindly replace deployment package defaults or claim course baseline verified.

Training profile:11k has1/531 failure and132/177 passing points,29k18/531 and131/177,55k4/531 and114/177. This also shows large sensitivity to deployment gains. Training profile is still official22dof nominal MuJoCo with trainingPD/limits/armature, not the original20dof IsaacLab environment. No actuator-delay/domain-randomization or physical-robot validation. No training run or default deployment model/gains changed; nothing pushed.

Reward peak (~51k–52k1000-window) differs from tracking-best candidate11k. Longer training is not a guarantee of better deployed walking.

Exports were produced in isolated remote evaluations directory by loading each trusted checkpoint's actor weights into the original complete exported wrapper; all checkpoints had empty observation-normalizer state and the run used no empirical normalization. SHA256 of each export is in models/manifest.json; adjacent contract JSON enables existing deployment checks. Model files stay in this evidence directory rather than replacing versioned42k.
