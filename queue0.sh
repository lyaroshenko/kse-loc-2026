python train.py --model xlm-roberta-base --run_name R1_xlmr_adamw_linear
python train.py --model xlm-roberta-base --run_name R2_xlmr_adamw_cosine --scheduler cosine --epochs 2
python train.py --model xlm-roberta-base --run_name R3_xlmr_adafactor --optim adafactor --lr 5e-5 --epochs 2
python train.py --model xlm-roberta-base --run_name R4_xlmr_lowlr_highwd --lr 1e-5 --wd 0.05 --epochs 2
