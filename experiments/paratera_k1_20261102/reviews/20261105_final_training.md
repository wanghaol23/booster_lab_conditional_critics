# K1 AMP final training review

Verified 2026-11-05 10:25 Asia/Shanghai. Run completed normally (exit0), 60001 iterations, final model60000 saved. Finished03:54 Beijing, elapsed52h22m. Final policy and discriminator parameters finite; all TensorBoard scalars finite.

1000-iteration window means:42k–43k total reward95.99, AMP20.38, episode17.79s, value loss0.409;45k–46k total10.31, value loss967.21;48k–49k reward95.78, value loss0.404;final1000 reward97.36, AMP21.24, task129.98, episode17.85s, value loss0.399, noise std0.661. Best1000-window51082–52081 reward98.49; final1000 approximately1.15% below that peak. Instability recovered around48k; later rewards plateau around97–98. This is modest improvement over42k, not proof of better physical gait or velocity tracking.

Final discriminator policy/expert predictions -6.04/+4.22 remain widely separated. AMP reward alone does not establish successful style imitation. Previous42k/48k nominalMuJoCo grid showed checkpoint-specific weaknesses and strong sensitivity to deployment PD. Final60k needs the same grid before replacing42k in the deployment bundle. No trainer restart, hyperparameter change or default deployment model update.

Files: training_curves.png (raw subsampled points +500-iteration moving means), metrics.json, analyze.py, complete TensorBoard event file. Red band marks43k–46k instability. Episode length converted with0.02s/controlstep. TensorBoard remote16006 is accessible via local SSH forward16006.
