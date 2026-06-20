# -Image-Compression-with-pwhgba

The proposed architecture is an improved Task-Adaptive Saliency-Oriented Deep Image Compression architecture using the Pixel-Wise Hyperplane-Guided Bit Allocation (PHGBA). As an extension of the backbone architecture of encoder-decoder compression, the new approach introduces two new deep learning models: (i) a Transformer-Based Hierarchical Entropy Module (THEM) which utilizes self-attention to capture long-range latent dependencies in order to achieve better entropy estimation, and (ii) a Channel-Wise Attention Residual Network (CARN) that refines the semantic saliency via multi-scale channel recalibration. These five components, namely the task-adaptive saliency estimator, the convolutional encoder-decoder backbone, the PHGBA module, THEM, and CARN, form a single semantically intelligent compression pipeline to enable adaptive, interpretable, and task-consistent image compression for modern AI-powered vision systems.
 
Figure 1. Proposed Model

3.1 Dataset Description 
The benchmark datasets were chosen for their suitability with respect to the proposed task-adaptive, saliency-based compression architecture. The original methodology employed DIV2K, MS COCO and Kodak; however an additional dataset, the CLIC 2020/2021 Professional and Mobile Track dataset, is recommended and included as it provides high resolution, compression-focused imagery specifically developed for learned image compression research. Table 1 summarises the suitability assessment.
The suitability assessment of each of the datasets for the proposed framework is summarized in the following table, including the recommended CLIC 2020/2021 dataset.

Dataset	Purpose	Suitability	Download Link	Recommendation
CLIC 2020/21	Training / RD	★★★★★	compression.cc/tasks/	Highly Recommended — purpose-built for learned compression
DIV2K	Backbone Training	★★★★☆	data.vision.ee.ethz.ch/cvl/DIV2K/	Recommended — high-res structural diversity
MS COCO	Task Evaluation	★★★★★	cocodataset.org	Essential — semantic supervision & detection evaluation
Kodak	RD Benchmarking	★★★★★	r0k.us/graphics/kodak/	Essential — universal compression benchmark

Note: All of the above datasets are freely accessible and are open-source. This framework is specifically recommended to use the dataset CLIC 2020/2021 as the main training dataset, since it is specially designed for learned image compression research, and also offers a larger and more challenging image distribution than DIV2K alone. The combination of CLIC with DIV2K for backbone training during pre-training and CARN saliency training is expected to lead to better generalisation and performance in terms of rate-distortion for various real world compression scenarios.
Dataset 1 — DIV2K (Diversity 2K) [30]
The DIV2K dataset (https://data.vision.ee.ethz.ch/cvl/DIV2K/) is a public dataset of high-resolution images of natural scenes of up to 2K resolution that can be downloaded freely. It is perfectly aligned to the compression backbone training goals of this framework. With its structural diversity and textural diversity, it is the most important source for learning fine-grained spatial representations in the encoder-decoder backbone. The encoder analysis transforms extract latent features:
y=g_a (I;θ_e )                                                         (1)
Here, I ∈ R^(H×W×3) is the input image, g_a(·) is the analysis transform, and θ_e are the encoder parameters. The DIV2K reconstruction distortion objective is:
D_r econ=‖I-Î‖₂²                                                                (2)
This loss function, known as mean squared loss, enables the backbone to maintain structural integrity across a wide range of textures and resolutions.

The following is a recap of the previous challenge that was proposed for replacement and/or addition: CLIC 2020/2021 (Challenge on Learned Image Compression)
The CLIC dataset (https://www.compression.cc/tasks/) is an open source state-of-the-art dataset particularly designed for learned image compression tasks. It includes more than 2000 high quality images captured professionally and while on the move, with a variety of scene types, resolutions and compression. CLIC also contains images that are captured under demanding low-light, high-motion and complex texture environments, thus representing real-world compression scenarios in intelligent vision pipelines, as opposed to DIV2K. The dataset is available for free download from the official CLIC website and offers a professional track and a professional mobile track. Using CLIC as the main training set or in combination with DIV2K is strongly recommended as the distribution shift in CLIC gives an added benefit of generalisation of the PHGBA module to diverse real world image distributions. The input preprocessing steps are followed normally as follows:
Ī=(I-μ)/σ                                                           (3)
where μ and σ are the channel-wise mean and standard deviation vectors of the dataset, respectively, computed on the CLIC training split.

The Common Objects in Context (MS COCO) [31] is a dataset consisting of multiple images of common objects from various contexts.
MS COCO (https://cocodataset.org/) is still an appropriate dataset for task-adaptive evaluation. It contains 118,000 training images with 80 object categories labeled with semantics, which meet the demand for semantic supervision in training the saliency estimator and the Channel-Wise Attention Residual Network (CARN). The ground truth for the objective of saliency training is the soft importance map generated from the annotation masks:
L_s al=‖S-M_s ‖₂²                                                                     (4)
In which S ∈ [0,1]^(H×W) is the predicted saliency map and M_s is the soft importance map obtained from the annotations.

Dataset 4 — Kodak PhotoCD Dataset [32]
The Kodak dataset is held for the sole purpose of rate-distortion benchmarking, and can be found at https://r0k.us/graphics/kodak/. It has 24 uncompressed images with 768×512 resolution, and offers a universal benchmark for evaluating the performance of PSNR, MS-SSIM and BPP against previous methods. No augmentation or resizing method is used during evaluation to ensure comparability.

3.2 Data Pre-Processing Pipeline
A hierarchical pipeline is applied in the same manner for all datasets to ensure stability in training and fairness in evaluation. All inputs of CLIC and DIV2K images are transformed to RGB and normalised to [0, 1] first. To minimize the memory usage of the GPUs and to maximize the number of training samples per GPU, random crops of 256×256 are extracted during training. Data augmentation is performed by adding horizontal flipping, 90, 180 and 270 degree rotations to the data to improve generalisation without geometric distortions to the data that are detrimental to spatial correspondence learning.

The patch-wise bitrate estimation for a latent representation y is given by:
R=E[-log₂p(ŷ)]                                                                    (5)
This corresponds to the quantized latent variable, ŷ = Q(y), and the probability model learned, p(ŷ). The two training goals for compression rate, reconstruction distortion and task preservation are:
L=λR+βD_r econ+γD_t ask                                              (6)
The parameters λ, β, and γ control the compromises made between bitrate efficiency, visual consistency, and semantic consistency of the image, respectively. A large β was observed to have better performance for CLIC in challenging scenarios with low light conditions, and a large γ was observed to have better performance in the MS COCO training phase to ensure task alignment. The aspect-ratio-preserving resize operation for MS COCO resizes the smaller dimension to be 640.The resize operation when using MS COCO (aspect-ratio-preserving) resizes the smaller one to 640 to match the requirements of the detection backbone. Kodak images are not pre-processed (modified) to meet normal benchmarking procedures.

3.3 Task-Adaptive Saliency Modelling
The input RGB image I ∈ R^(H×W×3) is fed to the task-adaptive saliency estimator f_sal(·) which generates a spatial importance map S, which measures the saliency of each pixel for different downstream tasks:
S=f_s al(I;θ_s )                                                                (7)
In this, S is a two-dimensional array of values in the range [0,1]^(H×W) representing normalised importance weights and θ_s are parameters of the learnable saliency network. Spatial location i is represented by S_i which specifies the relative importance of the location i for downstream task performance. This formulation is explicitly designed to maximize similarity to semantic goals, in contrast to visual-attention methods that rely on contrast/brightness.

CLIC and DIV2K images are first used to learn structural diversity, then, latent features are used to encode the textures and edges:
F=g_a (I)                                                          (8)
The magnitude of the gradient is an approximation of the structural prominence:
G=‖∇I‖                                                                          (9)
The saliency training loss is the loss on maps derived from annotations:
L_s al=‖S-M_s ‖₂²                                                   (10)
A task-aware loss is added, to ensure that the downstream detection performance matches:
L_t ask=L(T(I),T(Î))                                                 (11)
In this, the pre-trained object detector T(·) and the output divergence L between original and reconstructed images are measured. The overall saliency optimisation goal is:
L_t otal_s al=αL_s al+βL_t ask                                              (12)
The saliency map predicted by the model dictates the quantisation step size for each pixel:
Δ_i=Δ_b ase/(S_i+ε)                                                   (13)
This is so that when higher saliency is given smaller quantisation steps (finer precision) and when lower saliency is given larger quantisation (aggressive compression of background).

3.4 Deep Compression Backbone
The deep compression backbone is built upon a convolutional autoencoder architecture integrated with entropy modelling for efficient rate-distortion optimisation. The encoder compresses input image I into a compact latent representation:
y=g_a (I;θ_e )                                                                            (14)
Stacked convolutional layers with downsampling operations build up spatial hierarchy detection. Quantisation discretises the latent values:
ŷ=Q(y)                                                                              (15)
The decoder reconstructs the image from quantised latents:
Î=g_s (ŷ;θ_d )                                                                           (16)
where g_s(·) is the synthesis transform and θ_d denotes decoder parameters. The probability distribution of quantised latents is learned through a parametric prior, and the bitrate is approximated by:
R=E[-log₂p(ŷ)]                                                                     (17)
The backbone is primarily trained on CLIC and DIV2K images. Joint optimisation of the rate-distortion-task objective ensures that learned latent representations are simultaneously compact, semantically informative, and structurally faithful.
 
Figure 2: Working process of Deep Compression

3.5 Transformer-Based Hierarchical Entropy Module (THEM) 
Most of the existing entropy models used in learned compression models are based on local context or shallow hyperprior networks that lack the ability to model long-range spatial dependencies in the latent space. To address this, a novel entropy estimation component called Transformer Based Hierarchical Entropy Module (THEM) is proposed that uses scaled dot-product self-attention on flattened latent feature patches to capture complex non-local probability dependencies crucial for accurate entropy coding.

THEM first projects the image into a sequence of tokens, y ∈ R^(C×H/s×W/s) with s being the stride of the encoder.
Z=PatchEmbed(ŷ;θ_p e)                                                   (18)
Multi-head self-attention is then used to model inter-patch dependencies, where Z is a R^(N×D) matrix of N flattened spatial patches with embedding dimension D.Inter-patch dependencies are then modeled using multi-head self-attention, with Z being a matrix containing N flattened spatial patches with embedding dimension D.
Attn(Q,K,V)=softmax(QK^T/√d_k )·V                                        (19)
Q = ZW_Q, K = ZW_K and V = ZW_V are the query, key, and value projections, respectively, with d_k being the key dimension. The multi-head formulation is a concatenation of h parallel attention heads:
MultiHead(Z)=Concat(head₁,...,head_h )·W_O                                     (20)
The feed-forward network in each transformer block has two linear projections, followed by a GELU non-linearity:
FFN(x)=W₂·GELU(W₁x+b₁)+b₂                                              (21)
The output of the L-layer transformer encoder yields a more compact representation C of the context, which is then fed to the Gaussian entropy model, yielding per-channel mean and scale parameters:
μ_i,σ_i=f_d ecode(C_i;θ_d ec)                                              (22)
The entropy of each quantised latent element is then estimated to be:
H(ŷ_i )=-log₂N(ŷ_i;μ_i,σ_i )                                                           (23)
The total bitrate with THEM entropy estimator is now:
R_T HEM=Σ_i H(ŷ_i )                                                    (24)
The two are trained together, using a shared rate-distortion-task objective. The self-attention mechanism enables THEM to make probability predictions that take into account a wider range of image distributions, by using global image statistics learned from CLIC and DIV2K training, than those of purely convolutional context models. The following algorithm provides the full version of THEM's forward inference procedure.

Algorithm 1: Transformer-Based Hierarchical Entropy Module (THEM) Forward Pass
Input:  Quantized latent ŷ ∈ R^(C×h×w), transformer depth L, heads h_attn, dim D
Output: Estimated bitrate R_THEM, per-element (μ_i, σ_i) entropy parameters
─────────────────────────────────────────────────────────────────
Step 1: Flatten ŷ into patch tokens Z ← PatchEmbed(ŷ; θ_pe)  [Eq. 18]
         Z ∈ R^(N×D), where N = (h/p)(w/p), p = patch size
Step 2: Add positional encoding: Z ← Z + PE
Step 3: For l = 1 to L do:
   3a:  Compute Q_l = Z·W_Q, K_l = Z·W_K, V_l = Z·W_V
   3b:  A_l ← softmax(Q_l K_l^T / sqrt(d_k)) · V_l  [Eq. 19]
   3c:  MultiHead_l ← Concat(head_1,...,head_h)·W_O  [Eq. 20]
   3d:  Z ← LayerNorm(Z + MultiHead_l)
   3e:  Z ← LayerNorm(Z + FFN(Z))  [Eq. 21]
Step 4: C ← Z  (contextualized token sequence)
Step 5: For each token i:
   5a:  [μ_i, log σ_i] ← f_decode(C_i; θ_dec)  [Eq. 22]
   5b:  σ_i ← exp(log σ_i) + ε  (numerical stability)
Step 6: Compute per-element entropy:  H_i = -log_2 N(ŷ_i; μ_i, σ_i)  [Eq. 23]
Step 7: R_THEM ← Σ_i H_i  [Eq. 24]
Step 8: Return R_THEM, {(μ_i, σ_i)}_i
─────────────────────────────────────────────────────────────────
Note: Steps 3a–3e are performed with h_attn parallel attention heads.
      Weight matrices {W_Q, W_K, W_V, W_O} are learned jointly with backbone.

3.6 Channel-Wise Attention Residual Network (CARN)
Current saliency-based compression algorithms usually rely on a single scale importance map and are less accurate at estimating the semantic relevance of complex scenes with multi-scale object structure. In order to overcome this drawback, the second additional model called Channel-Wise Attention Residual Network (CARN) is proposed. CARN's saliency estimation is improved by multi-scale residual feature extraction and squeeze-and-excitation channel recalibration, which allows finer discrimination of relevant and irrelevant spatial regions at multiple levels of feature abstraction.

The input image I ∈ R^(H×W×3) is fed into a stack of K residual blocks, which are used to extract multi-scale feature maps from the image.The input image I is passed through a sequence of K residual blocks to generate multi-scale feature maps of the image. The k-th residual block calculates:
F^((k) )=F^((k-1) )+R_k (F^((k-1) );θ_r^k )                                                      (25)
where R_k(·) represents the k-th residual function comprised of two layers of convolution with batch normalisation and ReLU activation functions. Fine-grained gradient flow is preserved during training by the residual identity connection, and this is essential for the precise learning of pixel-wise importance assignments. In the channel recalibration step, squeeze and excitation attention is utilized on the middle feature map F^(k):
z^((k) )=GAP(F^((k) ) )=(1/HW) Σ_(h,w) F_(h,w)^((k) )                                      (26)
where GAP is the global average pooling, which gives channel descriptor z^(k) ∈ R^C. The excitation operator is a pair of fully connected layers to model inter-channel dependencies:
e^((k) )=σ(W₂·δ(W₁·z^((k) ) ))                                                         (27)
where δ(·) denotes ReLU activation, σ(·) denotes sigmoid function, W₁ ∈ R^(C/r × C) and W₂ ∈ R^(C × C/r) with r being the reduction ratio. The feature map is then scaled (by channel) to get the recalibrated feature map:
F̃^((k) )=e^((k) )⊙F^((k) )                                                                  (28)
where • represents channel-wise multiplication. The multi-scale saliency aggregation combines all the recalibrated features from all the K blocks:
S_C ARN=σ(W_a gg·Concat(F̃^((1) ),F̃^((2) ),...,F̃^((K) ) ))                                        (29)
where W_agg ∈ R^(1 × KC) is a row vector that maps concatenated features to a pixel-wise saliency score map S_CARN ∈ [0, 1]^(H×W). CARN is trained with a combination of both the annotation-supervised saliency loss and the task-preservation loss:
L_C ARN=α‖S_C ARN-M_s ‖₂²+β·L_t ask                                            (30)
The soft importance ground truth is M_s that is obtained from annotations of MS COCO and the detection divergence loss is L_task as defined in Equation (11). The refined saliency map S_CARN replaces the base saliency estimate in the PHGBA quantisation modulation:
Δ_i=Δ_b ase/(S_C ARN,i+ε)                                                         (31)
The multi-scale channel-attentive saliency estimation improves significantly the discrimination between foreground semantic important object structures and background structurally redundant regions, for efficient bitrate allocation and higher task preservation accuracy. The CARN forward procedure is described using Algorithm 2.

Algorithm 2: Channel-Wise Attention Residual Network (CARN) Forward Pass
Input:  Input image I ∈ R^(H×W×3), K residual blocks, reduction ratio r
Output: Refined saliency map S_CARN ∈ [0,1]^(H×W)
─────────────────────────────────────────────────────────────────
Step 1: Initial feature extraction:  F^(0) ← Conv(I; θ_0)
Step 2: For k = 1 to K do:
   2a:  Residual update: F^(k) ← F^(k-1) + R_k(F^(k-1))  [Eq. 25]
        (R_k = Conv → BN → ReLU → Conv → BN)
   2b:  Channel squeeze:  z^(k) ← GAP(F^(k))  [Eq. 26]
         z^(k) ∈ R^C, global average pooling over spatial dims
   2c:  Excitation: e^(k) ← σ(W_2 · ReLU(W_1 · z^(k)))  [Eq. 27]
         W_1 ∈ R^(C/r × C),  W_2 ∈ R^(C × C/r)
   2d:  Channel scaling: F̃^(k) ← e^(k) ⊙ F^(k)  [Eq. 28]
         (element-wise multiplication along channel axis)
Step 3: Multi-scale aggregation:
   3a:  Feat ← Concat(F̃^(1), F̃^(2), ..., F̃^(K)) along channel dim
   3b:  S_CARN ← σ(W_agg · Feat)  [Eq. 29]  (pixel-wise saliency)
Step 4: Compute loss for training:
   4a:  L_saliency = ‖S_CARN − M_s‖₂²
   4b:  L_CARN = α·L_saliency + β·L_task  [Eq. 30]
Step 5: Return S_CARN
─────────────────────────────────────────────────────────────────
Note: M_s is the MS COCO annotation-derived soft importance ground truth.
      S_CARN feeds directly into PHGBA quantization modulation (Eq. 13).

3.7 Pixel-Wise Hyperplane-Guided Bit Allocation (PHGBA)
The PHGBA module implements the adaptation of bit allocation in the latent feature space. A feature vector f_i ∈ R^d is built by taking three elements: (i) saliency value S_CARN,i refined by the CARN module, (ii) latent representation y_i of the backbone network at the same location as the feature, and (iii) neighbourhood contextual information reflecting local spatial dependencies. In this feature space a learnable hyperplane decision boundary is introduced:
H(f_i )=w^T f_i+b                                                   (32)
where w and b are trainable parameters. The "sigmoid" is used to map the output of the hyperplane to a continuous allocation weight:
α_i=σ(H(f_i ))=1/(1+exp(-(w^T f_i+b)))                                  (33)
The α_i are the normalised bit allocation factors for the various locations i. Then the adaptive quantisation step size is:
Δ_i=Δ_b ase/(α_i+ε)                                                     (34)
Low α_i (semantically unimportant, low saliency) get large (coarse) steps, and the background areas are aggressively compressed. This is the differentiability which means that there is no discontinuity in the gradient unlike hard ROI partitioning methods, and it is possible to train end-to-end. The CARN-enhanced saliency S_CARN is directly fed into the feature construction process of PHGBA, which uses a single scale saliency estimate. The multi-scale channel-recalibrated semantic information is propagated into hyperplane decision boundary learning, which leads to more accurate and semantically consistent spatial allocation boundaries.
 
Figure 3: Architecture of PHGBA

3.8 Joint Rate–Distortion–Task Optimization
The complete framework is end-to-end trained by a single optimisation objective combining compression efficiency, reconstruction fidelity, saliency accuracy, and preservation of the downstream task. Total Training loss is:
The total length of the line L_total is calculated using the following equation: λR_THEM + βD_recon + γD_task + δL_CARN.
where R_THEM is the bitrate estimated by the Transformer-Based Hierarchical Entropy Module (Equation 24), D_recon is the pixel-level reconstruction distortion, D_task is the downstream object detection loss, and L_CARN is the CARN saliency supervision loss. δ is a parameter that determines the value of the saliency refinement signal. With R_THEM, the estimation of entropy is now also global (not just local), thus minimizing the coding inefficiencies due to spatially correlated residuals in the latent representation. CARN loss (L_CARN) keeps the saliency maps well synchronized with the semantic object regions throughout the training process. The four-term objective ensures that the whole pipeline optimized for compression rate, reconstruction quality, saliency precision and task performance, resulting in a robust, interpretable, and deployable, four-term holistic compression framework for real-world AI vision systems.

The whole PHGBA framework consists of five mutually related components, which include the CARN enhanced task-adaptive saliency estimator, the convolutional encoder-decoder compression backbone, the PHGBA pixel-wise hyperplane allocation module, the THEM entropy model and the joint rate-distortion-task optimisation strategy. The information flows in the following manner. First, the image I is processed concurrently by the CARN saliency estimator and convolutional encoder. CARN generates the multi-scale saliency map S_CARN which directly gets passed to the PHGBA allocation module. The encoder maps I to Latent representation y, which is quantised to ŷ. THEM quantises the latent and uses efficient entropy estimation to generate globally context-aware entropy parameters (μ_i, σ_i) for each spatial location, which allows the estimation of the quantised bitrate. To produce the per-pixel allocation weight α_i, the combined feature vector—consisting of CARN saliency, encoder latents and spatial context—is fed into the learnable hyperplane decision boundary used by the PHGBA module. The adaptive quantisation step Δ_i is used accordingly: pixels that are semantically important are quantised at a higher precision, whereas the background regions are quantised more aggressively. The adapted quantised representation is then used to reconstruct Î by the decoder. All the terms for joints are added together and called L_total and are trained end-to-end through the whole pipeline. Overall, the proposed systematic integration of CARN's semantic precision and THEM's global entropy modelling in the context of the PHGBA is a theoretically interpretable and empirically validated task-aware image compression that represents a comprehensive approach..

