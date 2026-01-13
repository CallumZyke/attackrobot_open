# attackrobot_open

This project, named `attackrobot_open`, includes various modules and scripts for demonstrating and optimizing adversarial attacks using different methodologies.

## Usage

```
pip install -r requirements.txt

conda install tokenizers

conda install numpy 

conda install einops

conda install -c conda-forge opencv
```

After configuring the paths for the visa folder (which will be used as " from vima.utils import * ") and the paths for reading and saving data, we can directly run the code: 

```
python COS_abcd_48_max_greedy_both.py
```

After obtaining the adversarial prefixes:

```
python example_adv_prefix.py
```



## Project Structure

The repository is organized as follows:

- **attack_example.mp4**: Demonstration video showing an example of the attack. 

- **vima, requirements.txt**: Contains files from the VIMA project.

- **92M/**: Directory containing various files and experimental data related to ASR testing.

- **attackfromdemo/llm_attacks/**: Files derived from the GCG project, showcasing attacks related to language models.

- **optimize/**: Contains files related to different optimization processes, likely involving optimization algorithms and strategies, and the numbers of adversarial prefixes tokens are set to 48.

  - **Prob_cross_abcd_48_max_descent.py**

    Gradient Descent

  - **Prob_cross_abcd_48_max_greedy.py**

    GCG

  - **COS_abcd_48_max_greedy_both.py**

    Ours

  - **abcd_48_max_greedy.py**

    Lcontinuous in ablation study

  - **M_Prob_cross_abcd_48_max_greedy.py**

    M_GCG

- **backward/**: Contains code related to the backtracking process under the Gradient Descent (GD) method.

- **obs_action_tokens_after_xattn/, obs_action_tokens_after_self_attn/, predicted_action_tokens/, Prob/**: the features output by VIMA 200M without attack.

- **example_adv_prefix.py**: After obtaining the adversarial prefixes, these prefixes were added to the current file. The accuracy of VIMA 200M on various tasks was then measured with the random seed set to 42.



# 
