# Lesson 19: Contrastive Learning, CLIP ও Joint Embedding Architectures (JEPA) — মানুষ যেমন লেবেল ছাড়াই ছবি ও শব্দ মিলিয়ে শেখে, AI কীভাবে লেবেল ছাড়া পুরো দুনিয়া চেনে?

> **এক লাইনের মূল কথা:** এই অধ্যায়টি শেষ করলে তুমি বুঝতে পারবে কীভাবে কোনো মানুষের হাতে বানানো লেবেল ছাড়াই কেবল "কোন দুটি জিনিস একই এবং কোন দুটি আলাদা" — এই তুলনা (Contrastive Learning) দিয়ে CLIP ও JEPA-র মতো আধুনিক AI ছবি, লেখা ও বাস্তব দুনিয়ার গভীর অর্থ শেখে।

| মেটাডেটা | বিবরণ |
| :--- | :--- |
| **Repo Part** | `Part-15-AI-Math-and-Deep-Learning` |
| **Difficulty Tier** | `Level 0: Kids -> Level 3: Engineer / PhD+` |
| **আনুমানিক সময়** | `৫৫ মিনিট পড়া + ৭৫ মিনিট Build Challenge` |
| **পূর্বশর্ত (Prerequisites)** | [Lesson 06: RAG ও Embeddings](../07-rag-and-local-llms/lesson-06-rag-embeddings-quantization-and-local-llms.md), [Lesson 18: Post-Training Alignment](../19-post-training-rlhf-dpo-and-preference-alignment/lesson-18-post-training-rlhf-dpo-and-preference-alignment.md) |
| **সংশ্লিষ্ট অন্যান্য Part** | `Part-02-Thinking-Logic-Math`, `Part-04-Faith-Ethics-Character`, `Part-16-Applied-AI-Vision-Edge` |
| **Audio / Visual লিংক** | [Lesson 19 অডিও স্ক্রিপ্ট](lesson-19-audio-script.txt) |

## ১. The Hook (বাস্তব ধাঁধা বা কৌতূহলের প্রশ্ন)

* **দৃশ্যপট / প্রশ্ন:** একটা ২ বছরের বাচ্চাকে কখনো ১০ লাখ ছবির নিচে "এটা বিড়াল", "এটা কুকুর" লিখে মুখস্থ করানো হয় না। সে কেবল দু-একবার দেখে আর শুনেই নতুন যেকোনো বিড়াল, খেলনা বিড়াল বা আঁকা বিড়াল চিনে ফেলে। অথচ পুরোনো দিনের Supervised AI-কে একটি নতুন জিনিস চেনাতে হাজার হাজার হাতে লেবেল করা ছবি লাগত। তাহলে আধুনিক **CLIP** বা **JEPA** মডেলের মতো AI কীভাবে আগে কখনো না দেখা নতুন জিনিসকেও (Zero-Shot) নির্ভুলভাবে চিনে ফেলে?
* **প্রচলিত ভুল ধারণা (Common Myth):** অনেকে মনে করেন, AI কেবল ছবি আঁকা বা পিক্সেল মুখস্থ করেই দুনিয়া বোঝে। আসলে পিক্সেল-বাই-পিক্সেল মুখস্থ করা খুব দুর্বল পদ্ধতি; আধুনিক Self-Supervised AI পিক্সেল নয়, বরং একই অর্থের জিনিসগুলোকে একই গাণিতিক জায়গায় (**Shared Embedding Space**) কাছে টেনে এনে এবং ভিন্ন অর্থের জিনিসগুলোকে দূরে ঠেলে দিয়ে শেখে।

## ২. ELI5 ও Read-Aloud Layer (৫ বছরের শিশু ও একদম নতুনদের জন্য)

* **সহজ গল্প / উপমা (Analogy):** ধরো, তোমার টেবিলে চারটি কার্ড আছে—একটিতে আমের ছবি, একটিতে বিড়ালের ছবি, একটিতে "আম" লেখা, আরেকটিতে "বিড়াল" লেখা। তুমি এখন একটা চুম্বকের খেলা খেলছো। যে ছবি আর যে লেখা একই জিনিসের, তাদের মধ্যে আকর্ষণের চুম্বক বসিয়ে কাছে টেনে আনলে; আর যেগুলো আলাদা জিনিসের (যেমন আমের ছবির সাথে "বিড়াল" লেখা), তাদের উল্টো চুম্বক দিয়ে দূরে ঠেলে দিলে। লাখ লাখ ছবি আর ক্যাপশন নিয়ে এই "কাছে টানা আর দূরে ঠেলা"র খেলাটা খেলতে খেলতে তোমার মগজে একটা অদৃশ্য মানচিত্র তৈরি হয়ে যাবে। এটাই **Contrastive Learning**!
* **Mentor / Parent Read-Aloud Script:**
  > "তুমি কি কখনো খেয়াল করেছ, একটা আমকে দূর থেকে দেখলেও চেনো, কেটে রাখলেও চেনো, আবার ছবিতে আঁকা থাকলেও চেনো? তোমার কী মনে হয়, তুমি কি আমের প্রতিটা ফোঁটা রঙ মুখস্থ করেছ, নাকি আমের মূল ধারণাটা মনে রেখেছ?"

## ৩. First Principles Breakdown (গোড়া থেকে যুক্তি ও মূল কাঠামো)

1. **মৌলিক নিয়ম ১ (Dual Encoder ও Shared Embedding Space):** **CLIP (Contrastive Language-Image Pretraining)**-এর দুটি আলাদা ব্রেইন বা Encoder থাকে—একটি ছবির জন্য (**Image Encoder**), আরেকটি লেখার জন্য (**Text Encoder**)। উভয়েই নিজের ইনপুটকে একই মাপের সংখ্যা-ভেক্টরে (**Normalized Embedding Vector**) রূপান্তর করে। ফলে একটি ছবি এবং একটি বাংলা বা ইংরেজি বাক্য একই গাণিতিক মানচিত্রে দুটি বিন্দু হয়ে বসে।
2. **মৌলিক নিয়ম ২ (Attraction vs Repulsion — InfoNCE Loss):** একটি ব্যাচে যদি $N$টি (ছবি, ক্যাপশন) জোড়া থাকে, তবে মোট $N \times N$টি সম্ভাব্য জুটি তৈরি হয়। এর মধ্যে ঠিক কর্ণ বরাবর থাকা $N$টি জুটি হলো **Positive Pair** (সঠিক জোড়া), আর বাকি $N^2 - N$টি জুটি হলো **Negative Pair** (ভুল জোড়া)। ট্রেনিংয়ের সময় মডেল চায় প্রতিটি Positive Pair-এর **Cosine Similarity** যেন $+1$-এর কাছে যায়, আর সব Negative Pair যেন $0$ বা ঋণাত্মকের দিকে সরে যায়।
3. **মৌলিক নিয়ম ৩ (Pixel Prediction বনাম JEPA — Joint Embedding Predictive Architecture):** ইয়ান লেকুন (Yann LeCun)-এর প্রস্তাবিত **JEPA** আরও এক ধাপ এগিয়ে। একটি ভিডিওতে গাছের পাতা বাতাসে কীভাবে প্রতি পিক্সেল নড়বে তা অনুমান করা প্রায় অসম্ভব এবং অপ্রয়োজনীয়। তাই JEPA কাঁচা পিক্সেল অনুমান না করে, ছবি বা ভিডিওর একটি অংশ দেখে অন্য অংশের **Abstract Representation (Embedding)** অনুমান করে। এতে কম্পিউট খরচ কমে এবং মডেল বাস্তব দুনিয়ার পদার্থবিজ্ঞান ভালো বোঝে।
4. **কারণ ও ফলাফল (Cause & Effect):** ব্যাচ সাইজ ($N$) যত বড় হয় এবং **Hard Negatives** (খুব কাছাকাছি দেখতে কিন্তু ভিন্ন জিনিস, যেমন—চিতা বনাম জাগুয়ার) যত বেশি থাকে, মডেলের ভেতরের মানচিত্র তত নিখুঁত হয়। আর একবার মানচিত্র তৈরি হয়ে গেলে নতুন কোনো ক্লাসের নাম শুধু টেক্সট হিসেবে দিলেই (**Zero-Shot Classification**) মডেল কোনো নতুন ট্রেনিং ছাড়াই সেটি চিনে ফেলে।

```mermaid
flowchart LR
    I["ছবি (Image Input)"] --> IE["Image Encoder"]
    T["লেখা (Text Prompt)"] --> TE["Text Encoder"]
    IE --> V1["Normalized Image Vector u"]
    TE --> V2["Normalized Text Vector v"]
    V1 --> M["Cosine Similarity Matrix (u · v / τ)"]
    V2 --> M
    M --> P["Positive Pair: কাছে টানো (Pull)"]
    M --> N["Negative Pairs: দূরে ঠেলো (Push)"]
    P --> L["InfoNCE Contrastive Loss Update"]
    N --> L
```

## ৪. Deep Math, Science & Engineering Layer (গভীর তত্ত্ব — PhD+ মানদণ্ড)

* **মূল সমীকরণ / সূত্র:**
  দুটি ইউনিট ভেক্টর $u_i$ (ছবি) এবং $v_j$ (টেক্সট)-এর **Cosine Similarity**:
  $$\text{sim}(u_i, v_j) = \frac{u_i \cdot v_j}{\|u_i\| \|v_j\|}$$
  $N$ সাইজের ব্যাচের জন্য **InfoNCE (Noise-Contrastive Estimation) Loss**:
  $$\mathcal{L}_{\text{InfoNCE}}^{(i)} = -\log \frac{\exp(\text{sim}(u_i, v_i) / \tau)}{\sum_{j=1}^{N} \exp(\text{sim}(u_i, v_j) / \tau)}$$
  এখানে $\tau$ (Temperature) একটি শেখা-যোগ্য স্কেলিং প্যারামিটার। $\tau$ খুব ছোট হলে মডেল কেবল কঠিন **Hard Negatives**-এর ওপর বেশি মনোযোগ দেয়, আর $\tau$ বড় হলে সব নেগেটিভকে সমান গুরুত্ব দেয়।

| আর্কিটেকচার | শেখার পদ্ধতি | কী অনুমান করে? | শক্তি | দুর্বলতা |
| :--- | :--- | :--- | :--- | :--- |
| **Supervised CNN/ViT** | হাতে লেবেল করা ক্লাস | নির্দিষ্ট ক্লাস ID | ছোট ডেটাসেটে দ্রুত কাজ করে | নতুন অচেনা ক্লাসে শূন্য দক্ষতা |
| **CLIP (Contrastive)** | ইন্টারনেটের (ছবি, টেক্সট) জোড়া | Cosine Similarity | দুর্দান্ত Zero-Shot ও Search | বিশাল ব্যাচ সাইজ ও ডেটা লাগে |
| **Masked Autoencoder (MAE)** | ছবির অংশ ঢেকে রাখা | কাঁচা পিক্সেল (Pixels) | কোনো টেক্সট ছাড়াই শেখে | অপ্রয়োজনীয় পিক্সেল ডিটেইলে শক্তি নষ্ট |
| **JEPA (I-JEPA / V-JEPA)** | ছবির/ভিডিওর অংশ ঢেকে রাখা | Latent Embedding | দ্রুত, কম মেমোরি, গভীর বিশ্ব-ধারণা | Representation Collapse ঠেকাতে EMA লাগে |

* **কোড / হার্ডওয়্যার / সিস্টেম ডিজাইন (Runnable Python Simulation):**

```python
import math

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def normalize(v):
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]

def cosine_sim(a, b):
    return dot(normalize(a), normalize(b))

def infonce_loss(image_embs, text_embs, temperature=0.1):
    n = len(image_embs)
    total_loss = 0.0
    correct = 0
    for i in range(n):
        logits = [cosine_sim(image_embs[i], text_embs[j]) / temperature for j in range(n)]
        max_l = max(logits)
        exps = [math.exp(l - max_l) for l in logits]
        probs = [e / sum(exps) for e in exps]
        total_loss += -math.log(probs[i])
        if logits.index(max_l) == i:
            correct += 1
    return total_loss / n, (correct / n) * 100.0

labels = ["Cat", "Drone", "Mango", "Boat"]

# Before Contrastive Training (unaligned random-like vectors)
img_before = [
    [0.9, 0.2, 0.1, 0.4],
    [0.3, 0.8, 0.5, 0.2],
    [0.2, 0.4, 0.9, 0.1],
    [0.6, 0.1, 0.3, 0.7],
]
txt_before = [
    [0.2, 0.8, 0.3, 0.5],
    [0.8, 0.1, 0.2, 0.6],
    [0.5, 0.3, 0.2, 0.8],
    [0.1, 0.7, 0.9, 0.2],
]

# After Contrastive Training (aligned image-text embedding space)
img_after = [
    [0.96, 0.10, 0.05, 0.08],
    [0.08, 0.95, 0.12, 0.04],
    [0.06, 0.09, 0.97, 0.05],
    [0.11, 0.07, 0.04, 0.96],
]
txt_after = [
    [0.94, 0.14, 0.08, 0.06],
    [0.12, 0.93, 0.09, 0.07],
    [0.05, 0.11, 0.95, 0.09],
    [0.09, 0.06, 0.08, 0.94],
]

loss_b, acc_b = infonce_loss(img_before, txt_before, temperature=0.1)
loss_a, acc_a = infonce_loss(img_after, txt_after, temperature=0.1)

print("=== Contrastive Learning (CLIP / InfoNCE) Simulation ===")
print(f"Before Training -> InfoNCE Loss: {loss_b:.4f} | Zero-Shot Top-1 Accuracy: {acc_b:.1f}%")
print(f"After  Training -> InfoNCE Loss: {loss_a:.4f} | Zero-Shot Top-1 Accuracy: {acc_a:.1f}%")

# Zero-shot classification of a brand-new unseen image ("Flying Drone")
new_drone_img = [0.10, 0.92, 0.15, 0.05]
scores = [(labels[j], cosine_sim(new_drone_img, txt_after[j])) for j in range(len(labels))]
scores.sort(key=lambda x: x[1], reverse=True)
print("\nZero-Shot Query (New Unseen Image):")
for name, sim in scores:
    print(f"  Prompt '{name}': cosine similarity = {sim:.4f}")
print(f"Predicted Class: {scores[0][0]}")
```

* **যাচাইকৃত আউটপুট (Verified Output):**

```text
=== Contrastive Learning (CLIP / InfoNCE) Simulation ===
Before Training -> InfoNCE Loss: 4.9280 | Zero-Shot Top-1 Accuracy: 0.0%
After  Training -> InfoNCE Loss: 0.0009 | Zero-Shot Top-1 Accuracy: 100.0%

Zero-Shot Query (New Unseen Image):
  Prompt 'Drone': cosine similarity = 0.9975
  Prompt 'Mango': cosine similarity = 0.2804
  Prompt 'Cat': cosine similarity = 0.2651
  Prompt 'Boat': cosine similarity = 0.1382
Predicted Class: Drone
```

* **Edge Cases ও Failure Modes:**
  1. **Representation Collapse:** যদি নেগেটিভ জোড়া বা বিশেষ নিয়ম (যেমন EMA Target Encoder বা Variance-Covariance Regularization) না থাকে, তবে মডেল শর্টকাট নিতে গিয়ে সব ছবি আর লেখাকেই একই ভেক্টর `[0, 0, ..., 0]` বানিয়ে ফেলতে পারে—যাতে লস শূন্য হয়ে যায় কিন্তু মডেল কিছুই শেখে না।
  2. **Typographic Attack (লেখা দেখে ধোঁকা খাওয়া):** একটি আপেলের গায়ে কাগজে "iPod" লিখে ছবি তুললে CLIP অনেক সময় আপেলটিকে "iPod" বলে ভুল করে, কারণ সে ছবির ভেতরের লেখাকেও ভীষণ গুরুত্ব দেয়।
  3. **Compositional Blindness:** "একটি লাল বলের ওপরে নীল বক্স" বনাম "একটি নীল বলের ওপরে লাল বক্স"—এই ধরনের সূক্ষ্ম সম্পর্ক (Bag-of-Words সমস্যা) বুঝতে সাধারণ Contrastive মডেল মাঝেমধ্যে হিমশিম খায়।

## ৫. Game Theory & World Lens (কৌশলগত বিশ্লেষণ ও বাস্তব দুনিয়া)

| Game Theory উপাদান | এই অধ্যায়ের সাথে বাস্তব সংযোগ |
| :--- | :--- |
| **Players & Incentives** | ডেটা-মালিক (ওয়েবসাইট/ফটোগ্রাফার), মডেল-নির্মাতা (AI ল্যাব) এবং ডেভেলপার। নির্মাতারা চান কম খরচে সবচেয়ে বেশি সাধারণ জ্ঞান অর্জন করতে; হাতে লেবেলিং খুব ব্যয়বহুল হওয়ায় তাঁরা Self-Supervised ও Contrastive পথ বেছে নিয়েছেন। |
| **Dominant Strategy** | নির্দিষ্ট এক কাজের মডেল না বানিয়ে শক্তিশালী **Foundation Embedding Backbone** (যেমন CLIP বা SigLIP) তৈরি করা, যার ওপরে হাজারো Zero-Shot অ্যাপ্লিকেশন বিনা রি-ট্রেনিংয়ে চালানো যায়। |
| **Red-Ocean / Exploitation Trap** | অপরিষ্কার ও পক্ষপাতদুষ্ট ইন্টারনেট ক্যাপশন অন্ধভাবে স্ক্র্যাপ করলে সমাজের স্টেরিওটাইপ ও ভুল লেবেল মডেলের Embedding-এ ঢুকে পড়ে, যা পরে হাই-স্টেক্স অ্যাপে (যেমন নিরাপত্তা বা হেলথকেয়ার) মারাত্মক ভুল ঘটায়। |
| **Second-Order Effects** | ছবি, অডিও, টেক্সট ও সেন্সর ডেটা একই ভেক্টর স্পেসে আসায় এখন "ছবি দিয়ে গান খোঁজা" বা "লেখা দিয়ে সিসিটিভি ফুটেজ খোঁজা"র মতো সম্পূর্ণ নতুন শিল্প তৈরি হচ্ছে। |

## ৬. Ethical & Moral Anchor (ধার্মিকতা, নৈতিকতা ও চরিত্রের ভিত্তি)

মানুষের শেখার ক্ষমতাও তুলনা ও পার্থক্য করার ওপর দাঁড়িয়ে—সত্য বনাম মিথ্যা, ন্যায় বনাম অন্যায় (**ফুরকান** বা পার্থক্যকারী মানদণ্ড)। Contrastive Learning আমাদের শেখায় যে কেবল ভালো উদাহরণ দেখাই যথেষ্ট নয়, মন্দ ও বিভ্রান্তিকর উদাহরণ (Hard Negatives) থেকে নিজেকে আলাদা রাখতে পারলেই চরিত্র ও জ্ঞান স্পষ্ট হয়। আর AI প্রকৌশলী হিসেবে আমাদের নৈতিক আমানত হলো—যখন আমরা পাবলিক ডেটা দিয়ে Embedding তৈরি করি, তখন মানুষের ব্যক্তিগত ছবি বা মর্যাদাহানিকর ডেটা যেন অনুমতি ছাড়া ব্যবহার না হয় এবং মডেল যেন কোনো গোষ্ঠীর প্রতি বৈষম্যমূলক পক্ষপাত না দেখায়।

## ৭. Ultra-Creativity & Cross-Domain Synthesis (ESP ও নতুন উদ্ভাবন)

* **ESP + Ultra-Light Contrastive Lookup:** একটি সাধারণ `ESP` মাইক্রোকন্ট্রোলারে বিশাল CLIP মডেল চালানো সম্ভব নয়, কিন্তু তুমি একটি ছোট **Quantized Audio/Sensor Encoder** থেকে মাত্র `16`-ডাইমেনশনের Embedding বের করে `ESP`-এর ফ্ল্যাশে `5`টি ক্লাসের রেফারেন্স ভেক্টর জমা রাখতে পারো। এরপর কোনো ইন্টারনেট ছাড়াই `ESP` কয়েক মাইক্রোসেকেন্ডে **Dot Product** (Cosine Similarity) হিসাব করে বলে দিতে পারবে—এখন শোনা শব্দটা কি পানির পাম্পের স্বাভাবিক শব্দ, নাকি বিয়ারিং ভেঙে যাওয়ার শব্দ!
* **ক্রস-ডোমেইন সংযোগ:** `Part-02`-এর ভেক্টর ডট-প্রোডাক্ট, `Part-12`-এর Spatial Indexing (ভেক্টর ডাটাবেসে কাছের বিন্দু খোঁজা) এবং `Part-16`-এর Edge Vision—সবকিছুর সেতুবন্ধন হলো এই Joint Embedding Space।

## ৮. Build-from-Scratch Challenge (হাতে-কলমে চ্যালেঞ্জ ও ৳০ হোম এক্সপেরিমেন্ট)

* **৳০ হোম এক্সপেরিমেন্ট ("চোখ বন্ধ করে Contrastive Alignment"):**
  ১. ঘরের ৫টি ভিন্ন বস্তু নাও—চামচ, চাবি, প্লাস্টিকের বোতল, বই এবং কাপড়ের টুকরো।
  ২. একজন বন্ধুকে বলো চোখ বন্ধ করতে। প্রথমে কোনো নাম না বলে প্রতিটি বস্তু টেবিলে টোকা দিয়ে শব্দ শোনাও (Audio Modality) এবং হাতে স্পর্শ করাও (Tactile Modality)।
  ৩. এবার তাকে জিজ্ঞেস করো কোন দুটি জিনিসের শব্দ সবচেয়ে কাছাকাছি (যেমন চামচ ও চাবি — ধাতব) এবং কোনটি সবচেয়ে আলাদা (কাপড়)।
  ৪. খেয়াল করো, কোনো লিখিত লেবেল ছাড়াই মস্তিষ্ক কীভাবে স্পর্শ আর শব্দের একটি **Joint Embedding** বানিয়ে ফেলল!
* **প্রোগ্রামিং চ্যালেঞ্জ:** ওপরের Python কোডে `temperature` মান `0.1` থেকে বদলে `0.01` এবং `1.0` করে রান করো। দেখো InfoNCE Loss কীভাবে পরিবর্তিত হয় এবং কেন খুব ছোট বা খুব বড় `temperature` ট্রেনিং অস্থির করে তোলে।
* **Feynman Test:** ১০ বছরের একটি শিশুকে "Positive Pair", "Negative Pair" এবং "Zero-Shot" শব্দ তিনটি কোনো জটিল অঙ্ক ছাড়াই ২ মিনিটে বুঝিয়ে বলো।

## ৯. Self-Check Questions (নিজেকে যাচাই করো)

১. **Supervised Learning বনাম Contrastive Learning (CLIP)-এর সবচেয়ে বড় পার্থক্য কী?**
<details>
<summary>উত্তর দেখতে ক্লিক করো</summary>
Supervised Learning-এ নির্দিষ্ট কিছু হাতে-লেখা ক্লাস (যেমন ১০০০টি ক্যাটাগরি) মুখস্থ করানো হয়, তাই নতুন ক্লাস এলে আবার ট্রেনিং লাগে। অন্যদিকে CLIP ছবি ও প্রাকৃতিক ভাষার (Text) জোড়া থেকে একটি Shared Embedding Space শেখে, ফলে নতুন যেকোনো ক্লাসের নাম লিখে দিলেই Zero-Shot পদ্ধতিতে তা চেনা যায়।
</details>

২. **InfoNCE Loss-এ Temperature ($\tau$) প্যারামিটারের কাজ কী?**
<details>
<summary>উত্তর দেখতে ক্লিক করো</summary>
Temperature ($\tau$) Softmax ডিস্ট্রিবিউশনের তীক্ষ্ণতা নিয়ন্ত্রণ করে। কম $\tau$ কঠিন Negative জোড়াগুলোর (Hard Negatives) ওপর বেশি শাস্তি আরোপ করে, আর বেশি $\tau$ সব নেগেটিভকে প্রায় সমান ওজন দেয়।
</details>

৩. **JEPA কেন কাঁচা পিক্সেল অনুমান করার বদলে Latent Embedding অনুমান করে?**
<details>
<summary>উত্তর দেখতে ক্লিক করো</summary>
বাস্তব দুনিয়ার পিক্সেলে প্রচুর অপ্রয়োজনীয় নয়েজ থাকে (যেমন বাতাসে পাতার এলোমেলো নড়াচড়া বা আলোর ঝিলিক)। Latent Embedding অনুমান করলে মডেল অপ্রয়োজনীয় ডিটেইল বাদ দিয়ে মূল জ্যামিতি, বস্তু ও পদার্থবিজ্ঞানের নিয়ম শেখে।
</details>

## ১০. Mastery Checklist ও Navigation

- [ ] আমি Cosine Similarity এবং Shared Embedding Space কীভাবে কাজ করে তা ব্যাখ্যা করতে পারি।
- [ ] আমি ওপরের Python InfoNCE সিমুলেশনটি চালিয়ে `temperature` বদলে ফলাফল দেখেছি।
- [ ] আমি ৳০ হোম এক্সপেরিমেন্টটি করে Multimodal Alignment নিজে অনুভব করেছি।
- [ ] আমি জানি কীভাবে `ESP` ডিভাইসে ছোট Cosine Similarity লুকআপ দিয়ে অফলাইন Zero-Shot ম্যাচিং করা যায়।

| আগের অধ্যায় | মাস্টার সূচিপত্র | পরবর্তী অধ্যায় |
| :--- | :--- | :--- |
| [Lesson 18: Post-Training Alignment](../19-post-training-rlhf-dpo-and-preference-alignment/lesson-18-post-training-rlhf-dpo-and-preference-alignment.md) | [Part 15 README](../README.md) | আসছে (Lesson 20) |
