# Experimental datasets

This folder contains the **14 datasets** used in the Diff-REU paper experiments. Files are the original public copies (UCI / KEEL). No preprocessing is applied here.

Label convention in the paper: **1 = minority**, **0 = majority**.

| Paper name | File | Source |
|---|---|---|
| `spambase` | `spambase.csv` | UCI Spambase |
| `vehicle1` | `vehicle_silhouettes.csv` | UCI Statlog Vehicle Silhouettes (KEEL Vehicle1; minority class `saab`) |
| `contraceptive` | `contraceptive.csv` | UCI Contraceptive Method Choice |
| `communities` | `communities.data` | UCI Communities and Crime |
| `voting` | `voting-records.csv` | UCI Congressional Voting Records |
| `flare_f` | `flare-F.dat` | KEEL Solar Flare-F |
| `sonar` | `sonar.csv` | UCI Connectionist Bench (Sonar) |
| `online_shoppers` | `online_shoppers_intention.csv` | UCI Online Shoppers Purchasing Intention |
| `abalone_19_vs_10_11_12_13` | `abalone-19_vs_10-11-12-13.dat` | KEEL Abalone 19 vs 10-11-12-13 |
| `abalone_20_vs_8_9_10` | `abalone-20_vs_8-9-10.dat` | KEEL Abalone 20 vs 8-9-10 |
| `cleveland_0_vs_4` | `cleveland-0_vs_4.dat` | KEEL Cleveland 0 vs 4 |
| `ecoli_0_1_4_7_vs_2_3_5_6` | `ecoli-0-1-4-7_vs_2-3-5-6.dat` | KEEL Ecoli 0-1-4-7 vs 2-3-5-6 |
| `car_good` | `car-good.dat` | KEEL Car-good |
| `page_blocks0` | `page-blocks0.dat` | KEEL Page-blocks0 |

KEEL files retain their original headers. The @relation directive declares the dataset name, @attribute defines each attribute, and @data marks the beginning of the data section.

Please cite the original UCI / KEEL sources if you reuse these files.
