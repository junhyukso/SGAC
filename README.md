# [NeurIPS25] Improving Generative Behavior Cloning via Self-Guidance and Adaptive Chunking

![main](data/mainmain.png)


## Setup

Install dependencies of the diffusion policy
```
[isa]$ conda env create -f conda_environment.yaml
[isa]$ conda activate isa
```

Install additional dependencies
```
[isa]$ pip install -r requirement.txt
```

Download pre-trained checkpoints from BID (Note: This ckpt link is borrowed from officialy opend BID, not ours)
```
[isa]$ mkdir ckpt && cd ckpt 
[ckpt]$ gdown https://drive.google.com/drive/folders/19HzTWuIJGGf2Ezmw2IUzIWId_PhZbrSY?usp=sharing -O . --folder
```


Download Official diffusion policy online data.
```
[isa]& bash script/download_dataset.sh
```

## Evaluation

You can run our simulation enviornment evauluation by `bash script/[task_name]/eval_[method].sh` , as follows  :

- Vanilla Diffusion Policy
```
[isa]$ bash script/pusht/eval_random.sh
```


- Temporal Ensembling Baseline (EMA)
```
[isa]$ bash script/pusht/eval_ema.sh
```

- Bidirectional Decoding (BID)
```
[isa]$ bash script/pusht/eval_bid.sh
```

- Ours (Adaptive Chunking + Self Guidance)
```
[isa]$ bash script/pusht/eval_ours.sh
```
- Adaptive Chunking
```
[isa]$ bash script/pusht/eval_ac.sh
```
- Self Guidance
```
[isa]$ bash script/pusht/eval_sg.sh
```

## Results

| Vanilla Open-Loop | Vanilla Closed-Loop | Ours |
|:---:|:---:|:---:|
| <video src="dp/data/ol_seed=20021_ep=21.mp4" width="180" autoplay loop muted playsinline></video> | <video src="dp/data/cl_seed=20021_ep=21.mp4" width="180" autoplay loop muted playsinline></video> | <video src="dp/data/ours_perturb=1.0_w=2.23_tau=0.9_seed=20021_ep=21.mp4" width="180" autoplay loop muted playsinline></video> |

| Vanilla Open-Loop | Vanilla Closed-Loop | Ours |
|:---:|:---:|:---:|
| <video src="data/[ours_p=0.0003_ah=15_w=0.0_tau=0.0]rollout_pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate_ep8_failure.mp4" width="180" autoplay loop muted playsinline></video> | <video src="data/[ours_p=0.0003_ah=1_w=0.0_tau=0.0]rollout_pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate_ep8_failure.mp4" width="180" autoplay loop muted playsinline></video> | <video src="data/[ours_p=0.0003_ah=1_w=0.1_tau=1.0]rollout_pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate_ep8_success.mp4" width="180" autoplay loop muted playsinline></video> |


## Acknowledgements
Our implementation largely based on [BID](https://github.com/YuejiangLIU/bid_diffusion)(Bidirectional Decoding: Improving Action Chunking via Closed-Loop Resampling) repository released by the IRIS Lab at Stanford University.