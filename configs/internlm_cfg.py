# Copyright (c) InternLM. All rights reserved.
import os

FV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if "JOB_NAME" in os.environ:
    JOB_NAME = os.environ["JOB_NAME"]
else:
    JOB_NAME = os.path.basename(__file__).split(".py")[0]

VOCAB_FILE = os.path.join(FV, "vocab/Qwen3-30B-A3B-Base")
VOCAB_SIZE = 151936
model = dict(
    checkpoint=0.6,
    num_chunks=1,
    vocab_size=VOCAB_SIZE,
    embed_grad_scale=1,
    parallel_output=True,
    attention_type="GQA",
    hidden_size=2048,
    num_attention_heads=32,
    num_kv_attention_heads=4,
    mlp_layer_fusion=True,
    num_layers=32,
    multiple_of=1,
    no_bias=True,
    apply_post_layer_norm=False,
    dtype="torch.bfloat16",
    norm_type="rmsnorm",
    layer_norm_epsilon=1e-6,
    qk_interleaved=False,
    rope_base=10000.0,
)

hybrid_zero_optimizer = dict(
    # Enable low_level_optimzer overlap_communication
    overlap_sync_grad=True,
    overlap_sync_param=False,
    # bucket size for nccl communication params
    reduce_bucket_size=512 * 1024 * 1024,
    # grad clipping
    clip_grad_norm=1.0,
    # whether use new optm
    use_split_tensor_optim=False,
    # when use split tensor optm
    # Perform all gather with a set of parameters of all_gather_size
    all_gather_size=512 * 1024 * 1024,
)

parallel = dict(
    zero1=dict(size=1, fsdp=False),  # 32
    tensor=dict(size=1, mode="isp"),
    pipeline=dict(size=1, interleaved_overlap=True),
    weight=dict(size=1, overlap=True, memory_pool=False),
    expert=dict(size=1),
    expert_weight=dict(size=1, overlap=True, memory_pool=False),  # 32
    expert_zero1=dict(size=1),
)

ENABLE_SAVE_CKPT = True

# Training dataset root.
TRAIN_FOLDER: str = os.path.join(FV, "data/fact-deomposition/two-hop-facts/100000r_20f_5h2_80p/train")
VALID_FOLDER = None

TOTAL_STEP = 10000
VALID_EVERY = TOTAL_STEP + 99999

# Number of micro-batches per optimizer update.
MICRO_NUM = 1
VALID_MICRO_NUM = 1
GRADIENT_ACCUMULATION = MICRO_NUM

MICRO_BATCH_SIZE = 512  # packed_length = micro_batch_size * seq_len
SEQ_LEN = 256
MIN_LENGTH = 50

# Two settings: "streaming" and "tokenized"
# If set to "streaming", will use streaming dataset (on-the-fly tokenize)
# If set to "tokenized", will use pre-tokenized dataset
DATASET_TYPE = "streaming"
# If set to 1, will use streaming dataset v1; if set to 2, will use streaming dataset v2
STREAMING_DATASET_VERSION = 2
# Truncation rules for the pack process.
# `none`(streaming dataset v1)     | "cut"(streaming dataset v2) for pre-training
# `complete`(streaming dataset v1) | "pad"(streaming dataset v2) for fine-tuning tasks to keep the context intact.
PACK_DATASET_BREAK_MODE = "cut"

# if VALID_PACK_DATASET_BREAK_MODE set to None, won't use packed validation. Only v2 version is supported.
VALID_PACK_DATASET_BREAK_MODE = None
VALID_PACKED_LENGTH = SEQ_LEN

# If set to -1, will use SEQ_LEN as the max length of each sample
MAX_LENGTH_PER_SAMPLE = SEQ_LEN

# There are four tokenizer_wrapper types: "pretrain", "sft", "sft_multi_round", "fim", "online_prompt"
TOKENIZER_WRAPPER_TYPE = "pretrain"

LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.1

CHECKPOINT_EVERY = 1000
SNAPSHOT_FREQ = CHECKPOINT_EVERY // 4

# Ckpt folder format:
#  fs: 'local: /mnt/nfs/XXX'
# oss: 'boto3: s3://model_weights/XXX'
# InternTrain DCP checkpoint path. HuggingFace-format hf-* checkpoints are
# saved separately by the training patch's save_pretrained implementation.
SAVE_CKPT_FOLDER = f"local:{os.path.join(FV, 'workspace/interntrain_ckpts', JOB_NAME)}"

# If you want to train from scratch, set LOAD_CKPT_FOLDER to None.
LOAD_CKPT_FOLDER = None  # Resume paths are selected by --resume or --resume-from.

# NOTE: there are 2 params in LOAD_CKPT_FOLDER_INFO: content and ckpt_type.
# content should be in "all", "model", "sampler", "optimizer", "scheduler"
# ckpt_type should be in "internlm", "llama", "fuxi", "newton", "maibao", "plato", "to_internlm2", "internlm2"
LOAD_CKPT_FOLDER_INFO = dict(path=LOAD_CKPT_FOLDER, content=[
                             "all"], ckpt_type="internevo")

DATASET_WEIGHTS = {"fact_pretrain": 1.0}


ckpt = dict(
    # Save ckpt settings
    # If set to True, will save ckpt to save_ckpt_folder.
    enable_save_ckpt=ENABLE_SAVE_CKPT,
    save_ckpt_folder=SAVE_CKPT_FOLDER,  # Path to save ckpt.
    # Save ckpt frequency
    checkpoint_every=CHECKPOINT_EVERY,
    oss_snapshot_freq=SNAPSHOT_FREQ,
    # Load ckpt settings
    # If set to True, will auto-load the latest checkpoint in save_ckpt_folder.
    auto_resume=True,
    # If auto_resume is False, will load checkpoint from load_ckpt_folder.
    load_ckpt_info=LOAD_CKPT_FOLDER_INFO,
    # Other infos
    async_upload=True,
    async_upload_tmp_folder=os.path.join(FV, "workspace/tmp", f"internlm_tmp_ckpt_{JOB_NAME}"),
    stop_file_path=f"llm_alter/{JOB_NAME}.log",
)

# Frequency of checking the model weights under different process groups
parallel_check_freq = 1000

metric = dict(
    tensorboard_interval=100,
    metric_interval=1,
    skip_timer=False,
    tensorboard_max_queue=100 * 1024,
    tensorboard_flush_secs=60
)

# Use mmap version of meta data. Enabling this option helps prevent memory overflow,
# but you need to use tools/scripts/make_mmap_meta_file.py to pre-process meta data.
# '0' means that the mmap mode is not applicable, '1' means that the mmap mode is
# started for the *.npy file nearby, and '2' means that the mmap mode is further
# started for the *.npz file, which is more time-consuming but saves more memory.
MMAP_META_STAGE = 2

SUBSET_PARAMS = {}

data = dict(
    seed=4096,
    type=DATASET_TYPE,
    version=STREAMING_DATASET_VERSION,
    sft=False,  # if do sft training, set True
    tokenizer_wrapper=TOKENIZER_WRAPPER_TYPE,
    # Qwen Tokenizer 需要传入的信息
    tokenizer_cfg={
        'model_path': VOCAB_FILE,
        'type': 'internlm.data.tokenizers.Qwen2Tokenizer'},
    train_folder=TRAIN_FOLDER,
    valid_folder=VALID_FOLDER,
    vocab_file=VOCAB_FILE,  # pylint: disable=undefined-variable
    seq_len=SEQ_LEN,
    # Datasets with less than `MIN_LENGTH` will be discarded
    min_length=MIN_LENGTH,
    # micro_num means the number of micro_batch contained in one gradient update
    micro_num=MICRO_NUM,
    micro_bsz=MICRO_BATCH_SIZE,
    # defaults to the value of micro_num
    valid_micro_num=VALID_MICRO_NUM,
    total_steps=TOTAL_STEP,
    # defaults to 0, means disable evaluate
    valid_every=VALID_EVERY,
    pack_sample_into_one=False,
    skip_batches="",
    rampup_batch_size="",
    num_worker=12,
    gradient_accumulation=GRADIENT_ACCUMULATION,
    text_field="content",
    val_text_field="content",
    prompt_text_field="prompt",
    output_text_field="output",
    dataset_weights=DATASET_WEIGHTS,
    break_mode=PACK_DATASET_BREAK_MODE,
    drop_last=False,
    max_length_per_sample=MAX_LENGTH_PER_SAMPLE,
    # 以下字段本 run 均未启用（attribute 过滤 / FIM / 分组 meta），保持 None/空值即可
    meta_folder=None,
    mmap_meta_stage=MMAP_META_STAGE,
    attributes=None,
    prev_filter_func_str=None,
    dynamic_attributes_func_str=None,
    lazy_load_attribute=True,
    online_prompt=None,
    fim_conf=None,
    empty_cache_and_diag_interval=500,
    diag_outlier_ratio=1.1,
    # only work for TOKENIZER_WRAPPER_TYPE = "pretrain"
    # if set to True, each splited sample will have bos
    always_bos=False,
    valid_pack_mode=VALID_PACK_DATASET_BREAK_MODE,
    valid_packed_length=VALID_PACKED_LENGTH,
    valid_drop_last=False,
    subset_params=SUBSET_PARAMS,
    probe_size=-1,
    tokenizer_chunk_num=8,
)

grad_scaler = dict(
    fp16=dict(
        # the initial loss scale, defaults to 2**16
        initial_scale=2**14,
        # the minimum loss scale, defaults to None
        min_scale=1,
        # the number of steps to increase loss scale when no overflow occurs
        growth_interval=1000,
    ),
    # the multiplication factor for increasing loss scale, defaults to 2
    growth_factor=2,
    # the multiplication factor for decreasing loss scale, defaults to 0.5
    backoff_factor=0.5,
    # the maximum loss scale, defaults to None
    max_scale=2**24,
    # the number of overflows before decreasing loss scale, defaults to 2
    hysteresis=2,
)

loss = dict(label_smoothing=0.0)

adam = dict(
    lr=LEARNING_RATE,
    adam_beta1=0.9,
    adam_beta2=0.95,
    adam_beta2_c=0,
    adam_eps=1e-8,
    weight_decay=WEIGHT_DECAY,
)


beta2_scheduler = dict(
    init_beta2=adam["adam_beta2"],
    c=adam["adam_beta2_c"],
    cur_iter=-1,
)
