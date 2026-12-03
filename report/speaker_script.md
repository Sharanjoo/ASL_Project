# Final presentation: speaking script

9 minutes of slides + 3-minute live demo. Four speakers present the slides, and a fifth runs the demo.
Timings assume about 150 words per minute. Slide numbers match `report/final_deck.pptx`.

| Speaker | Slides | Topic | Time |
|---|---|---|---|
| Sharan | 1–4 | Problem, datasets, metrics (PCK, NME) | ~2:25 |
| Rohil | 5–6 | Architecture vs baselines, our architecture | ~1:54 |
| Prajeet | 7–9 | Stress test, keypoint accuracy, refinement | ~2:32 |
| Siva | 10, 12 | Sign recognition results, takeaways | ~1:15 |
| Timothy | 11 | Live demo | 3:00 |
| — | 13 | Team contributions (shown, not spoken) | — |

The scripted words for the slides (everything except the demo) take about 8:06 at 150 words per minute. Pauses, pointing and handoffs usually add about a minute, so that is roughly 9:06 against the 9 minutes.

---

## Sharan: problem, data and metrics (~2:25)

**Slide 1: Title (~10 s)**
> Hi, I'm Sharan, and we're Group 2. Our project is keypoint extraction for sign language recognition. I'll start with the problem; then Rohil, Prajeet and Siva cover the method and results, and Timothy will run a live demo.

**Slide 2: Domain and problem (~40 s)**
> Our domain is computer vision for accessibility: given a short video of someone signing one ASL word, predict which of 100 words it is. This is hard for three reasons. Video is high-dimensional, and the meaning sits in the hands, the mouth and the body together. Similar signs differ in small details, so one frame is often not enough. And real video is imperfect: hands get covered, motion blurs, frames drop. Our target is a model that stays accurate when the video is imperfect.

**Slide 3: Datasets and metrics (~50 s)**
> We use two datasets. WLASL100 is our sign dataset: 100 words, about 2,000 videos and 97 signers, with official train, validation and test splits. COCO-WholeBody gives us labeled body, face and hand keypoints, and we use it to train our keypoint extractor.
> For signs, we report top-1 accuracy, plus top-5 and macro-F1. The chart shows the published baselines on WLASL100: VGG-GRU at 26 percent, Pose-GRU at 46.5, Pose-TGCN at 55.4 and I3D at 65.9. Our keypoint-only model sits at 49.5, in the range of the pose-based baselines. The training setups differ, so treat this as a rough comparison. For keypoints, we use PCK and NME, which I'll explain next.

**Slide 4: How we measure keypoint accuracy (~50 s)**
> For every labeled point we measure how far the prediction is from the truth, and divide by a size, so errors are comparable across images: the person's box size on COCO, or the shoulder width on our signing videos. That's the normalized error, e.
> PCK at alpha is the share of points whose error is below alpha, so it's a hit rate, and higher is better. NME is simply the average error, so lower is better. A point the model misses counts as an error.
> Example: if the shoulders are 80 pixels wide, a wrist 6 pixels off has error 0.075, a hit at 0.1. A wrist 20 pixels off has error 0.25, a miss.
> Rohil will now show how our model differs from the baselines.

---

## Rohil: architecture (~1:54)

**Slide 5: Our architecture vs the baselines (~55 s)**
> So, how is our model different from the baselines? The four baselines are from the WLASL paper, and they fall into two groups. VGG-GRU and I3D work straight from the video pixels. Pose-GRU and Pose-TGCN work on keypoints, but they get those keypoints from OpenPose, an off-the-shelf tool. That's 55 body and hand points, and nothing on the mouth.
> We do three things differently. First, we trained our own keypoint extractor. It finds 73 points, including the mouth, and because it's ours, we can measure how accurate it is and improve it. Second, we added a refiner that's trained on keypoints from damaged video, so it learns to fix bad frames. And third, we don't just test on clean video. We test every model with occlusion, blur and missing frames.

**Slide 6: Our architecture (~60 s)**
> Here's what that looks like end to end. Stage 1 finds the keypoints. It's a ResNet-50 with three deconvolution layers on top, and it outputs 73 heatmaps, one per point. Wherever a heatmap peaks, that's the point, and how high the peak is tells us how confident the model is.
> Stage 2 is the refiner. For each frame, it looks at the two frames before and the two after, and a small Transformer uses that context to correct each point. The part in orange is the key idea: we train it on keypoints from frames we actually damaged, so it learns what broken keypoints look like.
> Then Stage 3 turns the 16 frames of keypoints into a word, using a two-layer bidirectional GRU, pooling over time, and a final layer over the 100 words.
> And down here, the damage goes in right at the start, before Stage 1. Prajeet's going to walk you through that.

---

## Prajeet: stress test and keypoint results (~2:32)

**Slide 7: Stress test and models (~40 s)**
> So how does our model cope when the video isn't perfect? We tested that by damaging the video in three ways. We cover one hand with a grey square, we blur the motion, or we black out some frames completely. Each one comes in a mild, medium and severe version. Every model sees exactly the same damage, so it's a fair comparison.
> We tested five setups. First, Stage 1 on its own. Then a simple fix that fills in weak points. Then a refiner trained on fake noise. Then our proposed refiner, trained on real damaged video. And finally a model that skips keypoints and looks straight at the pixels. We ran everything five times and averaged the results.

**Slide 8: Keypoint accuracy vs other extractors (~55 s)**
> First, we wanted to know how good our keypoints actually are. We measured how often our points land in the right spot, and how far off they are when they miss.
> We compared our Stage 1 with two ready-made tools: MediaPipe, and RTMW. We used RTMW instead of OpenPose because it's roughly twice as accurate, so it's a tougher test for us.
> On the standard benchmark, ours gets about 95 percent of points right, just behind RTMW at about 96, even though RTMW was trained on far more data. MediaPipe gets less than half, mainly because it often misses small hands. On our own signing videos, all three do well, and ours gets nearly 98 percent.
> The other baselines, VGG-GRU and I3D, don't produce keypoints, so we compare those on recognition accuracy only.

**Slide 9: Does refinement improve keypoints? (~50 s)**
> Next: does the refiner actually put the points in the right place? To test it, we damage a clip, run it through our model, and check the result against the correct answer from the clean frame.
> Overall, the refiner cuts the error by more than half. But almost all of that comes from missing frames. When a frame is blacked out, the refiner fills it in by looking at the frames around it, and with light damage it gets back almost to clean quality. For blur and the covered hand, it doesn't really change the points.
> Interestingly, the refiner trained on fake noise does nothing at all. So training on real damage is what makes the difference.
> Siva will now show what this means for actually recognizing signs.

---

## Siva: sign recognition and takeaways (~1:15)

**Slide 10: Sign recognition under damage (~40 s)**
> Now, do these improvements actually help us recognize signs?
> On damaged videos, adding our refiner raises accuracy from about 37 to 42 percent. That's roughly a six-percentage-point improvement, and the reported confidence interval supports that gain.
> RTMW still has the highest average, at about 44 percent, although our comparison doesn't establish a clear statistical difference.
> (Point to the missing-frames bars.)
> Our strongest result is when frames are severely missing: we reach about 30 percent, compared with RTMW's 24 percent. So the clearest benefit is recovering useful information when frames are missing.
> Timothy will now show the pipeline in action.

---

## Timothy: live demo (3:00)

**Slide 11: Live demo (~2:00 of speech, ~1:00 for the app)**
> I'll now cover the new features of our Streamlit app.
> The first is annotated playback of keypoint extraction from a video. Here I'll upload one example from the WLASL100 test set that we chose for the demo: the sign for "basketball." Our models never saw it during training. This feature runs our own Stage 1 model on every frame. It's a ResNet-50 we trained ourselves, not an off-the-shelf package, and it predicts 73 keypoints, including the mouth and both hands. Here's the video before, and here's the video after. You can see the hands, fingers and mouth being tracked throughout the sign.
> The next feature is the same model running live on the webcam. You can see it follows my hands, my fingers and my mouth as I move.
> The third feature is clean word classification. The full pipeline is run on 16 evenly spaced frames from the video. Stage 1 finds the keypoints, Stage 2 repairs any bad frames, and Stage 3 recognizes the word.
> Frame-only has no repair step. Temporal has a repair step trained on synthetic noise. Our Proposed model has a repair step trained on real damaged video. Each table shows that model's top five guesses. On the clean video, all three correctly say "basketball."
> The last feature is word classification under damage. Here's an example with severe missing frames, where 12 of the 16 frames are blacked out.
> Only our Proposed model still says "basketball." The other two get it wrong, and "basketball" isn't even in their top five. That's because our repair step learned from real damaged video how to rebuild the missing frames from the clean frames around them.
> This is one example; our full results across 258 test clips are on our slides. Next, Siva will continue with the takeaways and limitations.

---

## Siva: takeaways

**Slide 12: Takeaways and limits (~40 s)**
> What I'd take away from this is three things.
> First, our extractor comes close to RTMW on the COCO keypoint metric, about 95 versus 97 percent.
> Second, the more accurate extractors also perform better at recognizing signs in our comparisons.
> Third, in the separate subset experiment, refinement roughly halves average keypoint error, with the improvement coming from missing frames.
> We still can't explain the recognition gains under blur and occlusion from the measured point positions alone.
> And with a small test set and overlapping signers, performance on unseen signers remains untested.
> Here's our contributions.

---

## Team contributions (shown, not spoken)

**Slide 13: Team contributions.** Siva leaves this slide up after "Here's our contributions" and goes straight to questions. Each person should still know their own line in case they're asked.
> **Sharan:** the Stage 1 keypoint model and the Stage 3 classifier, plus the degradation and evaluation code, the WLASL hand labels and the NPU port.
> **Rohil:** the baseline comparisons (MediaPipe, RTMW and the raw-frame CNN), the five-seed runs with bootstrap intervals, the refined keypoint scores, and the slides and report.
> **Prajeet:** data preparation: selecting the WLASL100 subset and collecting the videos, sampling 16 frames per clip, and exploring the COCO-WholeBody annotations.
> **Siva:** the Stage 2 temporal refiner: the Transformer over a five-frame window, trained both on synthetic noise and on really degraded frames.
> **Timothy:** the Streamlit app from the demo: the keypoint explorer, the word recognition tab with damage options, and live webcam prediction.

**Siva, to close:**
> Thank you, we're happy to take questions.

---

## Architecture answer everyone should know (~30 s)

> Our model has three stages. Stage 1 is a keypoint extractor we trained ourselves: a ResNet-50 with three deconvolution layers that predicts 73 points per frame, including 20 on the mouth. Stage 2 is a small Transformer that looks at five neighbouring frames and corrects each point, and we train it on keypoints from damaged video. Stage 3 is a bidirectional GRU that classifies the 16-frame sequence into one of 100 words.
> The baselines differ in two ways. VGG-GRU and I3D learn straight from pixels, with no keypoints. Pose-GRU and Pose-TGCN use keypoints from OpenPose, a fixed tool with 55 points and no mouth, and nothing repairs bad frames. Because we train the extractor, we can measure its accuracy with PCK and NME, and we test every model under occlusion, blur and missing frames.

---

## Likely questions (who answers)

- **Why not OpenPose? (Prajeet)** It's hard to install on current CUDA and much weaker than RTMW: on COCO-WholeBody, published results give OpenPose 33.8 whole-body AP and 19.8 hand AP, against 70.1 and 66.3 for RTMW. So RTMW is a tougher baseline.
- **Why only about 50 percent accuracy? (Siva)** There are 100 classes, only about 14 training clips per word, and 2 to 4 test clips per word. The published pose baselines are in the same range. A tuned classifier reaches 59.6 on clean clips.
- **Are the refined-keypoint numbers from the main model? (Prajeet)** No. The main run's refiner checkpoints weren't kept, so those numbers come from refiners trained on a 680-clip subset. They probably understate the refiner. The top-1 results are from the full run.
- **Why does the refiner help under blur and occlusion? (Siva)** We don't know. The keypoint positions on the labeled frame don't change. The re-estimated confidence scores or other frames may explain it, but that's untested.
- **How is this different from Pose-GRU? (Rohil)** We learn the extractor ourselves, with 73 points including the mouth, add a refiner for damaged frames, and test under damage.
- **Why does the demo app score lower than the slides? (Timothy)** The app uses models from a smaller training run (680 training clips): 32.3% top-1 and 60.2% top-5 on its 161 clean test clips. The full run's checkpoints behind the slides were not kept.
