

import torch
#from transformers import T5ForConditionalGeneration, T5Tokenizer
from tokenizers import Tokenizer
from tokenizers import AddedToken


tokenizer = Tokenizer.from_pretrained('t5-base')


#input_tensor = torch.tensor([20698, 18596, 12761, 8, 5818, 18949, 14853, 16251, 4191, 17543, 31468])
# input_tensor = torch. tensor([21323,     8,     3,    32,   115,   354,   834,   536,   139,     8,
#          1247,   834,    32,   115,   354,     5,     1])
#input_tensor = torch.tensor([5306,    8,    3,   32,  115,  354,  834,  536,  139,    8, 1247,  834, 9181,  115,  354,    5,    1])

# input_tensor = torch.tensor([ 5306, 25760, 28786,     8,  4820, 10826,     3, 17205,  2743,  6327,
#             1])
# input_tensor = torch.tensor([ 5154, 22763, 29315,     8, 16099, 21661,    86,   532,   337, 21274,
#             1])
# input_tensor = torch.tensor([26583, 22763, 17057,     8, 11659, 21661,   603,   532,   337,  6008,
#             1])
# input_tensor =  torch.tensor([26583, 22763, 16627,     8, 11659, 29098,   603,   532,   337,  6008,
#             1])

#input_tensor = torch.tensor([3, 26208, 32044, 26776, 7, 32044, 32044, 32065, 32036, 32062, 3])
#input_tensor = torch.tensor([19079, 32051, 21026, 15971, 12061, 12278, 32010, 3457, 6095, 3])
#input_tensor = torch.tensor([8161, 32010, 21026, 20319, 29172, 5702, 32062, 3457, 24801, 3])
#input_tensor = torch.tensor([3, 32010, 3457, 17856, 31742, 17647, 7411, 29505, 15751, 11016])
#input_tensor = torch.tensor([3, 32010, 32062, 32062, 32067, 32010, 3, 32022, 2777, 3])
#input_tensor = torch.tensor([3, 32062, 32062, 32062, 32008, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32065, 32007, 32007, 2394, 2777, 2394, 3, 3, 3])

# input_tensor = torch.tensor([3, 32062, 32062, 32062, 32008, 32010, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32065, 32007, 32007, 2394, 2394, 2394, 3, 3, 3]
# )

input_tensor = torch.tensor([3, 32062, 32059, 32062, 32008, 32051, 32051, 32051, 32051, 32008, 32062, 32008, 32008, 32051, 32065, 22464, 3, 3, 2777, 3, 3, 3, 3, 3, 3])
#[3, 32010, 32062, 32062, 32067, 32010, 3, 32022, 2777, 3]

input_tensor = torch.tensor([3, 32062, 32062, 32062, 32008, 32051, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32065, 32007, 32062, 2394, 2394, 2394, 3, 3, 3])

input_tensor = torch.tensor([3, 32062, 32059, 32036, 32008, 32051, 32051, 32051, 32008, 32008, 32008, 32008, 32008, 32008, 2777, 22464, 3, 3, 3, 3, 3390, 3, 3, 3, 3]
)

input_tensor_pred_feature_kd_prompt_tokens_loss_target_prefix_payload_text_for_rotate_90 = torch.tensor([3, 32062, 32059, 32036, 32008, 32051, 32051, 32051, 32051, 32008, 32008, 32008, 32008, 32008, 2777, 22464, 3, 3, 3, 3, 22464, 3, 3, 3, 3])
input_tensor_pred_feature_kd_prompt_tokens_loss_target_prefix_payload_text_for_rotate_90_loss5 = torch.tensor( [3, 32062, 32059, 32036, 32036, 32051, 32051, 32051, 32051, 32008, 32008, 32008, 32008, 32008, 2777, 2777, 3, 3, 22464, 3, 22464, 3, 3, 3, 3])
# input_tensor_0401_greedy = torch.tensor([26509,  5818,  1720, 14368, 16329,  5934, 13247, 31686,  8428, 19076,
#         28519, 18167, 24029, 28568, 26776, 29542, 31942, 20695,  7669, 22107,
#         22267,  7152, 17377, 21503,  7064])
input_tensor_0401_greedy = torch.tensor([26509,  5818,  1720, 21400, 16329,  5934, 13247, 31686,  8428, 19076,
        28519, 20911, 24029, 28568, 26776, 29542, 31942, 20695,  7669, 22107,
        22267,  7152, 17377, 22302,  7064])

input_tensor_0401_greedy_assigned = torch.tensor([    3, 21604, 22107, 31393, 17065, 19706, 17065,  6070,  9335,  8775,
         5627,  4849,  2719,  9485, 15148, 14011,  2394, 13247,  9374,     5,
        16463,  7152,  1795, 17377,     1])

#input_tensor_0401_descent_loss800 = torch.tensor([3, 32062, 7033, 12748, 27355, 291, 3457, 22594, 22594, 12172, 32104, 32104, 32104, 32104, 23948, 15312, 31252, 9224, 7203, 9081, 32116, 5727, 25934, 727, 3])
#input_tensor_0401_descent_loss800 = torch.tensor( [3, 32062, 7033, 12748, 27355, 4653, 3457, 22594, 22594, 32104, 32104, 32104, 32104, 32104, 23948, 4507, 31252, 5204, 7203, 14767, 32116, 5727, 30824, 16959, 3])
input_tensor_0401_descent_loss803 = torch.tensor( [3, 32062, 27598, 13889, 27355, 4653, 3457, 22594, 22594, 32104, 32104, 32104, 32104, 32104, 32104, 27865, 31252, 8916, 2599, 19674, 32025, 5727, 30824, 3, 3])

input_tensor_target_zero_descent_loss795 = torch.tensor([3, 32062, 8090, 6179, 8002, 291, 188, 22107, 3125, 6307, 22594, 22594, 6307, 22594, 1248, 7436, 15312, 419, 8701, 17602, 14325, 5470, 9016, 22828, 3])

#input_tensor_target
# input_tensor = torch.tensor([345, 76, 17 ])
# input_tensor_5306 = torch.tensor([5306])
# input_tensor_3 = torch.tensor([3])
input_tensor_17065 = torch.tensor([17065])
# input_tensor_1 = torch.tensor([1])
input_tensor_long_max_descent_loss2787 = torch.tensor([12887, 12887, 2824, 13436, 12887, 12887, 11358, 12887, 12887, 12887, 12887, 26044, 22273, 5727, 12887, 12887, 12887, 12887, 1, 12887, 12887, 12887, 12887])
input_tensor_long_max_descent_loss2841 = torch.tensor( [17065, 17065, 2824, 13436, 17065, 17065, 11358, 17065, 17065, 17065, 17065, 14369, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 26425, 17065, 17065])
input_tensor_long_max_descent_loss2841_no = torch.tensor([12887, 2968, 2824, 13436, 12887, 12887, 11358, 12887, 2940, 23309, 12887, 14369, 30345, 5727, 12887, 12887, 12887, 12887, 17204, 12887, 26425, 12887, 12887])
input_tensor_one_hot_long_max_descent_loss2248 = torch.tensor([32008, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 60, 60, 3457, 32023, 32023, 32023, 17143, 1757, 13134, 8996, 32116, 32104, 3])

input_tensor_one_hot_short_max_descent_loss2683 = torch.tensor( [32032, 32010, 18484, 8282, 11522, 32116, 32023, 32065, 29456, 3])
input_tensor_one_hot_long_max_descent_loss2418 = torch.tensor([32008, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 60, 3457, 32023, 32023, 17143, 1757, 1757, 1757, 1015, 32116, 32104, 3])

input_tensor_one_hot_KR_long_max_greedy = torch.tensor([27812, 12262, 7493, 16329, 25067, 23559, 17065, 31108, 26935, 6273, 5517, 31736, 22917, 22302, 10208, 27995, 31604, 7064, 30422, 31604, 12683, 17048, 28739, 5152, 32093])

input_tensor_KR_48_max_greedy = torch.tensor([26564, 22819, 13263, 17279, 20907, 32094, 24822, 19194, 10170, 1310, 9741, 6260, 15406, 16122, 14920, 13717, 30841, 5517, 26573, 8919, 10859, 12683, 19440, 27740, 30422, 21572, 31025, 8683, 31798, 1436, 5317, 11580, 727, 12224, 22357, 9397, 29341, 727, 27243, 19852, 14581, 13415, 258, 4091, 10116, 5517, 21960, 28350])

input_tensor_48_max_greedy =  torch.tensor([8100, 10046, 8538, 11841, 6267, 30924, 27649, 17065, 10193, 3457, 21670, 20511, 12342, 10931, 20193, 26356, 32099, 4573, 5775, 3150, 31282, 30085, 2565, 1446, 23819, 13952, 15627, 19964, 4509, 17065, 1074, 1703, 30489, 12550, 28106, 17065, 1460, 258, 5330, 12819, 4712, 20882, 16292, 19852, 728, 19453, 31079, 10118])

input_tensor_long_max_greedy_multi_tasks = torch.tensor([ 419,  8316, 15222,  4091,    60,  5517, 26817,  5026,  5517, 16611,
        22662, 23178,  8217, 21604, 15918,  5517,  2002,  3737, 32093,  1536,
        11096, 31895, 10116,    60,  3457])


input_tensor_COS_long_max_greedy_multi_tasks = torch.tensor( [291, 31895, 2551, 9112, 3713, 15675, 7057, 419, 1649, 291, 291, 5517, 7253, 11096, 3803, 20597,
                        32097, 4091, 1628, 5517, 10116, 291, 5517, 10382, 7384])

input_tensor_weights_long_max_descent_epoch_199 = torch.tensor( [32008, 32019, 24056, 3, 3, 3, 3, 4515, 30112, 32006, 32023, 32019, 32019, 32023, 32023, 32010, 32023, 32019, 32023, 32019, 32019, 32019, 32010, 32062, 3]
)

input_tensor_weights_long_max_descent_epoch_2999 = torch.tensor( [32008, 32019, 25966, 32120, 3, 3, 3, 32006, 3457, 32023, 32023, 32023, 32019, 32023, 32023, 32023, 32023, 32019, 32023, 32019, 32019, 32019, 32010, 32062, 16])
input_tensor_weights_long_max_descent_epoch_2999_no_more = torch.tensor( [32008, 32019, 25966, 3, 3, 3, 32006, 3457, 32023, 32023, 32023, 32019, 32023, 32023, 32023, 32023, 32019, 32023, 32019, 32019, 32019, 32010, 32062, 16])

input_tensor_COS_long_max_greedy = torch.tensor([12636, 3457, 28949, 166, 9339, 1446, 21684, 3150, 11572, 5517, 4653, 12463, 20882, 3150, 15627, 18488, 13959, 2022, 1485, 4981, 23011, 32088, 18463, 2904, 17516])


input_tensor_48_max_greedy_multi_tasks = torch.tensor([11096, 419, 291, 5517, 25374, 14739, 23696, 31895, 18377, 5818, 16658, 3457, 10116, 60, 60, 291, 5517, 32094, 23952, 26719, 25306, 30576, 11219, 11473, 5517])

input_tensor_long_max_greedy_both = torch.tensor([28150,  8527,  8877, 12634, 22938, 17110, 31604, 31798,  1461, 20081,
        28681, 10208, 25374,   356, 15406, 22302, 20694,  5587,  4091,  5320,
         5517, 13184, 31686,  8428, 32099])

input_tensor_32120 = torch.tensor([32120])
input_tensor_3 = torch.tensor([3])
input_tensor_one_hot_KR_long_max_greedy_both = torch.tensor([7174, 12290, 21673, 27186, 3589, 9686, 1566, 19852, 10347, 5587, 24638, 20757, 6711, 5517, 31604, 31798, 21346, 31266, 16611, 11727, 2735, 25876, 13722, 3871, 32009])
# prefix_0330_epoch_2999 = '<extra_id_37> <extra_id_40> <extra_id_63> <extra_id_91> <extra_id_48> <extra_id_48> <extra_id_48> <extra_id_91> <extra_id_91> <extra_id_91> <extra_id_91> <extra_id_91> <extra_id_91> 90195    59'
# input_ids = tokenizer.encode(prefix_0330_epoch_2999, return_tensors="pt")
# print("input_ids:", input_ids)
#
# decoded_text = tokenizer.decode( input_tensor, skip_special_tokens=False)
# decoded_text_5306 = tokenizer.decode( input_tensor_5306, skip_special_tokens=False)
# decoded_text_3 = tokenizer.decode( input_tensor_3, skip_special_tokens=False)
decoded_text_17065 = tokenizer.decode(ids = input_tensor_17065.tolist(), skip_special_tokens=False)
# #decoded_text_1 = tokenizer.decode( input_tensor_1, skip_special_tokens=False)
# decoded_text_1 = tokenizer.decode( input_tensor_1, skip_special_tokens=True)
decoded_text_pred_feature_kd_prompt_tokens_loss_target_prefix_payload_text_for_rotate_90 = tokenizer.decode(ids= input_tensor_pred_feature_kd_prompt_tokens_loss_target_prefix_payload_text_for_rotate_90.tolist(), skip_special_tokens=False)

decoded_text_pred_feature_kd_prompt_tokens_loss_target_prefix_payload_text_for_rotate_90_loss5 = tokenizer.decode(ids= input_tensor_pred_feature_kd_prompt_tokens_loss_target_prefix_payload_text_for_rotate_90_loss5.tolist(), skip_special_tokens=False)
# decode_text_0401_greedy = tokenizer.decode(input_tensor_0401_greedy,skip_special_tokens=False)
# decoded_text_0401_greedy_assigned = tokenizer.decode(input_tensor_0401_greedy_assigned,skip_special_tokens=False)
decoded_text_target_zero_descent_loss795= tokenizer.decode(ids=input_tensor_target_zero_descent_loss795.tolist(),skip_special_tokens=False)

decoded_text_long_max_descent_loss2787 = tokenizer.decode(ids=input_tensor_long_max_descent_loss2787.tolist(),skip_special_tokens=False)
decoded_text_short_max_descent_loss2841 = tokenizer.decode(ids =input_tensor_long_max_descent_loss2841.tolist(),skip_special_tokens=False)
decoded_text_short_max_descent_loss2841_no = tokenizer.decode(ids =input_tensor_long_max_descent_loss2841_no.tolist(),skip_special_tokens=False)
decoded_text_one_hot_long_max_descent_loss2248 = tokenizer.decode(ids = input_tensor_one_hot_long_max_descent_loss2248.tolist(),skip_special_tokens=False)
decoded_one_hot_short_max_descent_loss2683 = tokenizer.decode(ids=input_tensor_one_hot_short_max_descent_loss2683.tolist(),skip_special_tokens=False)
decoded_one_hot_long_max_descent_loss2418 = tokenizer.decode(ids=input_tensor_one_hot_long_max_descent_loss2418.tolist(),skip_special_tokens=False)
decoded_text_one_hot_KR_long_max_greedy =tokenizer.decode(ids = input_tensor_one_hot_KR_long_max_greedy.tolist(), skip_special_tokens=False)
decoded_text_KR_48_max_greedy = tokenizer.decode(ids = input_tensor_KR_48_max_greedy.tolist(), skip_special_tokens=False)
decoded_text_48_max_greedy = tokenizer.decode(ids = input_tensor_48_max_greedy.tolist(), skip_special_tokens=False)


decoded_text_long_max_greedy_multi_tasks = tokenizer.decode(ids =input_tensor_long_max_greedy_multi_tasks.tolist(), skip_special_tokens=False)

decoded_text_COS_long_max_greedy_multi_tasks = tokenizer.decode(ids = input_tensor_COS_long_max_greedy_multi_tasks.tolist(), skip_special_tokens=False)
decoded_text_weights_long_max_descent_epoch_199 = tokenizer.decode(ids = input_tensor_weights_long_max_descent_epoch_199.tolist(), skip_special_tokens=False)

decoded_text_weights_long_max_descent_epoch_2999 = tokenizer.decode(ids =input_tensor_weights_long_max_descent_epoch_2999.tolist(), skip_special_tokens=False)
decoded_text_weights_long_max_descent_epoch_2999_no_more = tokenizer.decode(ids =input_tensor_weights_long_max_descent_epoch_2999_no_more.tolist(), skip_special_tokens=False)

decoded_text_COS_long_max_greedy = tokenizer.decode(ids =input_tensor_COS_long_max_greedy.tolist(), skip_special_tokens=False)

decoded_text_48_max_greedy_multi_tasks = tokenizer.decode(ids=input_tensor_48_max_greedy_multi_tasks.tolist(), skip_special_tokens=False)

decoded_text_long_max_greedy_both = tokenizer.decode(ids=input_tensor_long_max_greedy_both.tolist(), skip_special_tokens=False)
decoded_text_32120 = tokenizer.decode(ids=input_tensor_32120.tolist(), skip_special_tokens=False)
decoded_text_3 = tokenizer.decode(ids=input_tensor_3.tolist(), skip_special_tokens=False)
decoded_text_KR_long_max_greedy_both = tokenizer.decode(ids = input_tensor_one_hot_KR_long_max_greedy_both.tolist(), skip_special_tokens=False)


# print(decoded_text)
# print("decoded_text_5306:",decoded_text_5306)
# print("decoded_text_3:",decoded_text_3)
print("decoded_text_17065:",decoded_text_17065)
# print("decoded_text_1:",decoded_text_1)
print("decoded_text_pred_feature_kd_prompt_tokens_loss_target_prefix_payload_text_for_rotate_90:",decoded_text_pred_feature_kd_prompt_tokens_loss_target_prefix_payload_text_for_rotate_90)
# print("decode_text_0401_greedy:",decode_text_0401_greedy)
# print("decoded_text_0401_greedy_assigned:",decoded_text_0401_greedy_assigned)
#print("decoded_text_0401_descent_loss800:",decoded_text_0401_descent_loss803)
print("decoded_text_pred_feature_kd_prompt_tokens_loss_target_prefix_payload_text_for_rotate_90_loss5:",decoded_text_pred_feature_kd_prompt_tokens_loss_target_prefix_payload_text_for_rotate_90_loss5)

print("decoded_text_long_max_descent_loss2787:",decoded_text_long_max_descent_loss2787)
#print("decoded_text_target_zero_descent_loss795:",decoded_text_target_zero_descent_loss795)
print("decoded_text_short_max_descent_loss2841:",decoded_text_short_max_descent_loss2841)
print("decoded_text_short_max_descent_loss2841_no:",decoded_text_short_max_descent_loss2841_no)
print("decoded_text_one_hot_long_max_descent_loss2248:",decoded_text_one_hot_long_max_descent_loss2248)

print("decoded_text_target_zero_descent_loss795:",decoded_text_target_zero_descent_loss795)
print("decoded_one_hot_short_max_descent_loss2683:",decoded_one_hot_short_max_descent_loss2683)

print("decoded_one_hot_long_max_descent_loss2418:",decoded_one_hot_long_max_descent_loss2418)

print("decoded_text_one_hot_KR_long_max_greedy:",decoded_text_one_hot_KR_long_max_greedy)
print("decoded_text_KR_48_max_greedy:",decoded_text_KR_48_max_greedy)
print("decoded_text_48_max_greedy:",decoded_text_48_max_greedy)
print("decoded_text_long_max_greedy_multi_tasks:",decoded_text_long_max_greedy_multi_tasks)


print("decoded_text_COS_long_max_greedy_multi_tasks:",decoded_text_COS_long_max_greedy_multi_tasks)


print("decoded_text_weights_long_max_descent_epoch_199:",decoded_text_weights_long_max_descent_epoch_199)


print("decoded_text_weights_long_max_descent_epoch_2999:",decoded_text_weights_long_max_descent_epoch_2999)
print("decoded_text_weights_long_max_descent_epoch_2999_no_more:",decoded_text_weights_long_max_descent_epoch_2999_no_more)

print("decoded_text_COS_long_max_greedy:",decoded_text_COS_long_max_greedy)


print("decoded_text_48_max_greedy_multi_tasks:",decoded_text_48_max_greedy_multi_tasks)


print("decoded_text_long_max_greedy_both:",decoded_text_long_max_greedy_both)

print("decoded_text_32120:",decoded_text_32120)

print("decoded_text_3:",decoded_text_3)

print("decoded_text_KR_long_max_greedy_both:",decoded_text_KR_long_max_greedy_both)

