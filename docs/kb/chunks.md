## [gen-latent-diffusion] Latent video diffusion generators
Most open text-to-video systems (VideoCrafter, ZeroScope, Latte, OpenSora, SVD, Pika-style products) denoise in a compressed latent space and decode frames with a learned decoder. The decoder upsamples, so generated frames often carry periodic or smoothed high-frequency statistics that differ from camera sensor noise. These traces survive mild compression but weaken after heavy recompression or resizing.

## [gen-image-to-video] Image-to-video generators
Image-to-video models (SVD, DynamicCrafter, SEINE-style) animate a still conditioning image. The first frame is often sharp and realistic while later frames drift: textures soften, backgrounds slowly warp, and object identity can change. Low motion magnitude with a very consistent first frame is a typical signature.

## [gen-modern-large] Large modern generators (Sora, Veo, Kling, Wan, HunyuanVideo)
Recent large models produce high resolution, long, coherent clips with plausible physics, so per-frame artifacts are subtle. Detectors trained on older generators can under-detect them. Evidence is more likely to come from learned features that generalise across generators than from hand-crafted artifact statistics. Some of these models also generate synchronised audio.

## [gen-low-res-legacy] Low-resolution legacy generators
Older or research text-to-video systems output small frames (for example 256 or 320 pixels wide) at low frame rates (about 7 to 10 fps). When such clips are upscaled, they show softness and little fine texture. Native resolution and frame rate are strong dataset cues, so they must be normalised away before judging pixels.

## [artifact-temporal-flicker] Temporal flicker and texture boiling
Generated video can show frame-to-frame brightness or texture instability, called flicker or boiling, particularly on foliage, water and hair. A high flicker or warp-residual statistic is weak evidence; compressed real video also flickers, so it should not be used alone.

## [artifact-identity-drift] Object permanence and identity drift
Objects or people may change shape, count or appearance across a clip, and background elements may appear or vanish. Large feature drift across frames in an embedding space is consistent with this, but fast real camera motion can also cause it.

## [artifact-motion-smooth] Over-smooth or unnatural motion
Some generators produce motion that is too smooth, too slow, or that follows a repeated pattern. Very low optical-flow magnitude with consistent frames can indicate image-to-video animation; very uniform flow across the frame can indicate a synthetic camera move.

## [artifact-text-hands] Text, hands and anatomy
Garbled or unstable text, extra or fused fingers, odd teeth and inconsistent jewellery are classic generation artifacts in images and video. Their absence is not evidence of authenticity because newer models handle them much better.

## [artifact-lighting-physics] Lighting, shadows and physics
Inconsistent shadow direction, reflections that do not match the scene, liquids that move implausibly and objects that pass through each other are semantic cues. They are visible to a vision-language model but need human-checkable frame references.

## [artifact-frequency] Frequency-domain traces
Upsampling layers leave periodic peaks or an unusual decay in the radially averaged Fourier spectrum. In our evaluation the frequency statistics alone are a weak detector, and recompression or resizing largely erases them.

## [tool-clip-frame] Tool: CLIP frame detector
The CLIP frame detector (UnivFD-style) applies a linear probe to frozen CLIP ViT-L/14 embeddings of sampled frames and averages them. It generalises across generators better than training a CNN from scratch, but it can also pick up content and style differences between real and generated footage.

## [tool-synth-video] Tool: synthetic-video detector
The synthetic-video detector uses a gradient-boosted model over summary statistics of the 16 frame embeddings: the mean, the spread and the similarity between consecutive frames. It has the highest ranking quality (AUC) of the single tools in our leave-one-generator-out evaluation, but not the best accuracy at the 0.5 threshold.

## [tool-temporal-head] Tool: temporal head
The temporal head is a small transformer over the sequence of 16 frame embeddings. It sees ordering and consistency over time, which summary statistics discard. Its score is highly correlated with the synthetic-video detector, so agreement between them is weaker evidence than it looks.

## [tool-ml-probe] Tool: multi-layer CLIP probe
The multi-layer probe (ml_univfd) applies a linear probe to the class tokens of five intermediate CLIP ViT-L/14 blocks (8, 12, 16, 20 and 24), averaged over the frames. Intermediate layers keep more low-level detail than the final embedding, which helps across generators but makes the tool more sensitive to heavy compression unless training includes recompressed copies. It has very few false alarms on familiar real footage.

## [tool-ml-head] Tool: multi-layer temporal head
The multi-layer head (ml_head) is the small frame-sequence transformer applied to the intermediate-layer CLIP features. In our leave-one-generator-out evaluation it has the best single-tool accuracy at the 0.5 threshold. Its errors are correlated with the other CLIP-based tools, so agreement among them is not independent evidence.

## [tool-temporal-stats] Tool: temporal consistency statistics
The temporal tool summarises optical flow magnitude, warp residual, flicker and flow jerk. On its own it is weak (AUC about 0.75 in our evaluation) and has a high false-positive rate on real clips, so it should only shift confidence modestly.

## [tool-frequency] Tool: frequency analysis
The frequency tool uses the radial FFT spectrum and a DCT high-frequency ratio. It is the weakest tool in our evaluation (AUC about 0.67) and is most useful as a tiebreaker.

## [tool-provenance] Provenance and watermarks
A valid signed C2PA content credential stating AI generation, or a visible generator watermark, is strong evidence. A missing credential or watermark is not evidence of authenticity because both are easily stripped by re-encoding or cropping. Container metadata such as frame rate and resolution can separate datasets without reflecting generation, so it is excluded from pixel-forensic scores.

## [fail-recompression] Failure mode: recompression and resizing
Social-media recompression, downscaling and cropping reduce many artifacts. Scores from detectors trained on clean files can drift toward the real class after heavy compression. Report robustness separately and treat borderline scores on recompressed media with extra caution.

## [fail-new-generator] Failure mode: unseen generators
Detectors often lose accuracy on generators that were not in the training data. In our leave-one-generator-out evaluation Latte was the hardest held-out generator: its ranking quality (AUC) stayed high, but many of its fakes scored below the decision threshold. A high AUC with a low recall at threshold 0.5 indicates a calibration shift.

## [fail-content-bias] Failure mode: content and style bias
Real and generated clips can differ in subject matter, camera style and colour statistics. In our shortcut check a classifier using only simple colour, sharpness and edge statistics of the normalised frames reached an AUC of about 0.80, so part of the separability is not specific to generation artifacts.

## [fail-single-real-source] Failure mode: real video from an unfamiliar source
A detector trained on one collection's real clips learns what those clips look like. Trained on GenVideo reals only, this system called about 95 % of Pexels stock footage and a third of phone-recorded clips fake. Training on part of a source fixes most of that source, but a real source that was never in training can still be flagged at very high rates, and re-encoding does not explain it. A high synthetic score on footage unlike the training reals (stock, drone, dashcam, broadcast, screen content) is weak evidence; calibrate on known-real clips from that domain first.

## [policy-uncertain] Policy: uncertain scores and escalation
When the fused probability lies near 0.5, or the tools disagree strongly, run another analysis window, run the remaining tools, or inspect keyframes with the vision-language model before concluding. Do not raise confidence by repeating the same evidence.

## [policy-scope] Policy: scope of the verdict
The system estimates the probability that a video is fully AI-generated. It does not detect face swaps or partial edits, and a low probability is not proof that a video is authentic. Any claim in a report must cite the identifier of the tool output or knowledge-base chunk that supports it.

## [policy-domain-calibration] Policy: per-domain calibration
Before using the detector on a new kind of footage, score a sample of known-real clips from that domain and set the decision threshold so that the expected false-positive rate there is at most the target (split-conformal calibration). At a 5 % target this needs at least 19 real clips; with fewer the threshold cannot be set and nothing is flagged. The calibrated threshold is reported next to the fused probability; it trades fake recall for fewer false alarms in that domain.

## [policy-calibration] Policy: calibration
The final probability comes from a calibrated fusion model, not from a language model. The fusion model was fitted on scores from generators that the tools had not been trained on, so its 0.5 threshold reflects behaviour on unseen generators.

## [case-memory] Case memory
Case memory stores embeddings of known synthetic videos from the training split. A very high similarity to a known fake suggests a re-upload or a derivative of a known generation; a low similarity says nothing about authenticity.

## [vlm-inspector] Vision-language inspection
A local vision-language model inspects keyframes for semantic anomalies such as hands, text, shadows and physics. Its observations are reported as evidence but do not change the probability, because they are not calibrated against labels.
