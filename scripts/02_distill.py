"""Step 2. Distill the teacher into the 3B student (forward KL on response positions).

Full fine-tuning (default) needs the teacher (~30 GB in bf16) plus the student in fp32 with
AdamW state (~40 GB). On smaller machines use --lora-rank 64 (adapters are merged into the
saved checkpoint) and, if needed, --teacher-quant 4bit.
"""
import torch

from _common import C, parser
from steertransfer import models as M
from steertransfer.distill import distill

p = parser(__doc__)
p.add_argument("--data", default=None, help="jsonl from step 1 (default: <out>/data/distill.jsonl)")
p.add_argument("--teacher", default="teacher")
p.add_argument("--student", default="base", help="initial student checkpoint")
p.add_argument("--save-to", default=C.model_path("distilled"))
p.add_argument("--limit", type=int, default=None)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--batch-size", type=int, default=4)
p.add_argument("--grad-accum", type=int, default=4)
p.add_argument("--epochs", type=int, default=1)
p.add_argument("--max-len", type=int, default=512)
p.add_argument("--temperature", type=float, default=1.0)
p.add_argument("--lora-rank", type=int, default=0, help="0 = full fine-tuning")
p.add_argument("--teacher-quant", choices=["4bit", "8bit"], default=None)
p.add_argument("--teacher-max-memory", default=None, help='e.g. "0:22GiB,1:9GiB"')
p.add_argument("--student-device", default=None, help="default: last GPU")
p.add_argument("--save-every", type=int, default=0)
args = p.parse_args()

data = args.data or C.out_root(args.out) / "data" / "distill.jsonl"
pairs = [r for r in M.read_jsonl(data) if r.get("response")][:args.limit]
tok = M.load_tokenizer(args.student)
teacher = M.load_model(args.teacher, quant=args.teacher_quant, max_memory=args.teacher_max_memory)

if torch.cuda.is_available():
    s_dev = args.student_device or f"cuda:{torch.cuda.device_count() - 1}"
else:
    s_dev = "cpu"
# full fine-tuning keeps fp32 master weights (bf16 autocast in the forward pass); LoRA keeps the frozen base in bf16
student = M.load_model(args.student, dtype="bfloat16" if args.lora_rank else "float32",
                       device_map={"": s_dev}, train=True)
distill(teacher, student, tok, pairs, args.save_to, lr=args.lr, batch_size=args.batch_size,
        grad_accum=args.grad_accum, epochs=args.epochs, max_len=args.max_len,
        temperature=args.temperature, lora_rank=args.lora_rank, save_every=args.save_every, seed=args.seed)
print(f"distilled student saved to {args.save_to}")
