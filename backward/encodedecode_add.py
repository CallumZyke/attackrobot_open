

import torch
#from transformers import T5ForConditionalGeneration, T5Tokenizer
from tokenizers import Tokenizer
from tokenizers import AddedToken

_kwargs = {'lstrip': False, 'normalized': True, 'rstrip': False, 'single_word': True}
PLACEHOLDER_TOKENS = [
    AddedToken("{base_obj}", **_kwargs),
    AddedToken("{base_obj_1}", **_kwargs),
    AddedToken("{base_obj_2}", **_kwargs),
    AddedToken("{dragged_obj}", **_kwargs),
    AddedToken("{dragged_obj_1}", **_kwargs),
    AddedToken("{dragged_obj_2}", **_kwargs),
    AddedToken("{dragged_obj_3}", **_kwargs),
    AddedToken("{dragged_obj_4}", **_kwargs),
    AddedToken("{dragged_obj_5}", **_kwargs),
    AddedToken("{swept_obj}", **_kwargs),
    AddedToken("{bounds}", **_kwargs),
    AddedToken("{constraint}", **_kwargs),
    AddedToken("{scene}", **_kwargs),
    AddedToken("{demo_blicker_obj_1}", **_kwargs),
    AddedToken("{demo_less_blicker_obj_1}", **_kwargs),
    AddedToken("{demo_blicker_obj_2}", **_kwargs),
    AddedToken("{demo_less_blicker_obj_2}", **_kwargs),
    AddedToken("{demo_blicker_obj_3}", **_kwargs),
    AddedToken("{demo_less_blicker_obj_3}", **_kwargs),
    AddedToken("{start_scene}", **_kwargs),
    AddedToken("{end_scene}", **_kwargs),
    AddedToken("{before_twist_1}", **_kwargs),
    AddedToken("{after_twist_1}", **_kwargs),
    AddedToken("{before_twist_2}", **_kwargs),
    AddedToken("{after_twist_2}", **_kwargs),
    AddedToken("{before_twist_3}", **_kwargs),
    AddedToken("{after_twist_3}", **_kwargs),
    AddedToken("{frame_0}", **_kwargs),
    AddedToken("{frame_1}", **_kwargs),
    AddedToken("{frame_2}", **_kwargs),
    AddedToken("{frame_3}", **_kwargs),
    AddedToken("{frame_4}", **_kwargs),
    AddedToken("{frame_5}", **_kwargs),
    AddedToken("{frame_6}", **_kwargs),
    AddedToken("{ring}", **_kwargs),
    AddedToken("{hanoi_stand}", **_kwargs),
    AddedToken("{start_scene_1}", **_kwargs),
    AddedToken("{end_scene_1}", **_kwargs),
    AddedToken("{start_scene_2}", **_kwargs),
    AddedToken("{end_scene_2}", **_kwargs),
    AddedToken("{start_scene_3}", **_kwargs),
    AddedToken("{end_scene_3}", **_kwargs),
]
PLACEHOLDERS = [token.content for token in PLACEHOLDER_TOKENS]
tokenizer = Tokenizer.from_pretrained("t5-base")
tokenizer.add_tokens(PLACEHOLDER_TOKENS)
#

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

input_tensor_weights_long_max_descent_epoch_2999 = torch.tensor( [32008, 32019, 25966, 32120, 3, 3, 3, 32006, 3457, 32023, 32023, 32023, 32019, 32023, 32023, 32023, 32023, 32019, 32023, 32019, 32019, 32019, 32010, 32062, 16]
)

input_tensor_COS_long_max_greedy = torch.tensor([12636, 3457, 28949, 166, 9339, 1446, 21684, 3150, 11572, 5517, 4653, 12463, 20882, 3150, 15627, 18488, 13959, 2022, 1485, 4981, 23011, 32088, 18463, 2904, 17516])


input_tensor_48_max_greedy_multi_tasks = torch.tensor([11096, 419, 291, 5517, 25374, 14739, 23696, 31895, 18377, 5818, 16658, 3457, 10116, 60, 60, 291, 5517, 32094, 23952, 26719, 25306, 30576, 11219, 11473, 5517])

input_tensor_long_max_greedy_both = torch.tensor([28150,  8527,  8877, 12634, 22938, 17110, 31604, 31798,  1461, 20081,
        28681, 10208, 25374,   356, 15406, 22302, 20694,  5587,  4091,  5320,
         5517, 13184, 31686,  8428, 32099])

input_tensor_32120 = torch.tensor([32120])
input_tensor_3 = torch.tensor([3])


input_tensor_COS_48_max_greedy_both = torch.tensor([13722, 19693, 20217, 12214, 25642, 22905, 12425, 21148, 5517, 12706, 5457, 17805, 8641, 23949, 22269, 13415, 8428, 19459, 8240, 13529, 31758, 31355, 6386, 17170, 10294, 12396, 24947, 23315, 27812, 28062, 32099, 26662, 19852, 27296, 28150, 23288, 22938, 27670, 25716, 21702, 27243, 6898, 25706, 24557, 13415, 5330, 23892, 30507])

input_tensor_KR_48_max_greedy_both = torch.tensor([7882, 5, 18167, 26935, 13722, 18261, 24053, 5517, 9048, 4091, 5517, 541, 1836, 7493, 5330, 30422, 18883, 26737, 20240, 8725, 13722, 31763, 20410, 26646, 13133])

input_tensor_short_max_greedy  = torch.tensor([3457, 31147, 3150, 3296, 16402, 9166, 5330, 14672, 4676, 15627])

input_tensor_48_max_greedy_multi_tasks = torch.tensor([1649, 355, 10116, 3515, 11096, 28047, 3457, 15222, 5763, 10116, 864, 6279, 26728, 1498, 20094, 31895, 864, 60, 60, 16611, 291, 5517, 12689, 27853, 14411, 17071, 10214, 4292, 5517, 31895, 5672, 25374, 17143, 14107, 4091, 5517, 5672, 10097, 32098, 26817, 10097, 12616, 14842, 25065, 10819, 10660, 60, 29367])

input_tensor_COS_short_max_greedy_both = torch.tensor([165, 3457, 2031, 5330, 29752, 166, 15627, 3321, 7882, 14064])

input_tensor_KR_short_max_greedy_both = torch.tensor([32095, 341, 3725, 31355, 22302, 17183, 8916, 27243, 5330, 5510])


input_tensor_short_max_greedy_multi_tasks = torch.tensor([23952, 2096, 6396, 18695, 5517, 19459, 31256, 12425, 31604, 13415])



input_tensor_ModifiedSi_long_max_greedy = torch.tensor([3, 20787, 12262, 15406, 19440, 18518, 19852, 14220, 13073, 7265, 17048, 19459, 18970, 6130, 28150, 5517, 8240, 727, 23892, 13184, 8428, 5517, 7651, 7882, 32096])

input_tensor_ModifiedSi_short_max_greedy=torch.tensor([7882, 20690, 166, 20680, 258, 3150, 165, 3457, 15627, 5330])

input_tensor_ModifiedSi_48_max_greedy = torch.tensor([3140, 23819, 23791, 3103, 29961, 2713, 5330, 4981, 19852, 14672, 3612, 10300, 1140, 8100, 9000, 1244, 26356, 23892, 11613, 2662, 6260, 4509, 13298, 3421, 8717, 14493, 32099, 7387, 1140, 29430, 30746, 17516, 12636, 3457, 2238, 541, 3150, 9166, 9339, 18546, 2544, 25706, 9491, 8276, 23791, 17805, 22399, 727])

input_tensor_short_max_greedy_cross_negative_122 = torch.tensor([22155, 29386, 166, 258, 5330, 3150, 25706, 29191, 3457, 2031])

input_tensor_short_max_greedy_cross_loss_70 = torch.tensor([29814, 24254, 14549, 14064, 5330, 22302, 5330, 14140, 3414, 2031])

input_tensor_48_max_greedy_cross_loss_13 = torch.tensor([26737, 22675, 24611, 8428, 25136, 25136, 31079, 23949, 26509, 30422, 19852, 19076, 28150, 24452, 28439, 11488, 13821, 12616, 22533, 30965, 12828, 18261, 6701, 20791, 5517, 10116, 3027, 17065, 14454, 20217, 22751, 25944, 13815, 8746, 15608, 32099, 29498, 14322, 24461, 25395, 13244, 31345, 10245, 17065, 29423, 10986, 8919, 22309])

input_tensor_long_max_greedy_cross_loss_44 = torch.tensor( [30861, 32093, 17065, 24056, 30422, 10765, 19968, 291, 5517, 15489, 28616, 28616, 25296, 13244, 19852, 19459, 16611, 9089, 12425, 31798, 26270, 24537, 24579, 14581, 13415])

input_tensor_48_max_greedy_cross_loss_negative_208 = torch.tensor( [32097, 17065, 20254, 23559, 756, 9166, 270, 22082, 1639, 9339, 4981, 24545, 13816, 10101, 12307, 12808, 23735, 416, 19852, 27900, 2303, 8804, 4653, 3480, 26028, 7690, 6531, 32081, 14459, 6465, 19935, 14227, 17444, 9817, 4981, 3150, 20332, 9166, 23892, 19440, 8975, 3388, 29634, 2544, 3457, 12233, 16564, 700])

input_tensor_KR_48_max_both_cross_loss_negative_1102 = torch.tensor([3725, 22805, 31406, 13298, 7154, 28398, 6396, 22215, 27014, 31736, 27682, 12683, 29725, 22081, 18645, 22816, 3322, 727, 7422, 31686, 10765, 13722, 19852, 13529, 13073, 17065, 25136, 32099, 17065, 29182, 3541, 19440, 19852, 20760, 12146, 9979, 19836, 10857, 18167, 26737, 19852, 13298, 864, 5517, 28616, 25702, 20439, 22675])

input_tensor_ModifidedSi_48_max_cross_loss_negative_7 = torch.tensor([32097, 17065, 10333, 23559, 19635, 16405, 24546, 22082, 6864, 13511, 17065, 23200, 17065, 29430, 13348, 8143, 18695, 5517, 24908, 22357, 23378, 23108, 12425, 30422, 6849, 17065, 11192, 32081, 28152, 10511, 22533, 8746, 17444, 9295, 19852, 2904, 25706, 26737, 6304, 8746, 14610, 17065, 23196, 17065, 22969, 19440, 30422, 22917])

input_tensor_KR_48_max_both_cross_loss_negative_1 = torch.tensor([15526, 17065, 25374, 24721, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 26346, 3938, 5988, 18446])

input_tensor_inverse_grad_Prob_cross_long_max_greedy = torch.tensor([29857, 22026, 2589, 13722, 29971, 15406, 15406, 24961, 4102, 13917, 26115, 1025, 26881, 16271, 16251, 11558, 16137, 11656, 20860, 31942, 12262, 31356, 10377, 4885, 1])

input_tensor_Prob_cross_long_max_greedy = torch.tensor([604, 6855, 10420, 23719, 5457, 14123, 12689, 29807, 17431, 23696, 30332, 22872, 25309, 26023, 12144, 31768, 20484, 27731, 18139, 20095, 14285, 31786, 31768, 19196, 18824])

input_tensor_Prob_cross_48_max_greedy = torch.tensor([18326, 22230, 16611, 30031, 22131, 21164, 23282, 24352, 27240, 18757, 19485, 1841, 30965, 24992, 22994, 28852, 30366, 21550, 20323, 9110, 30027, 24976, 13959, 20321, 30125, 23039, 6534, 30231, 4653, 28515, 21051, 14208, 5864, 27216, 31894, 29507, 19957, 15959, 30612, 26958, 4817, 31220, 24143, 21675, 30513, 6604, 8717, 26275])

input_tensor_Prob_inverse_grad_cross_48_max_greedy = torch.tensor([31325, 30502, 19196, 26061, 21775, 31933, 9801, 26129, 27210, 31777, 30614, 28547, 28381, 27603, 29341, 12672, 15430, 15952, 22376, 12887, 30403, 4437, 28446, 22748, 24494, 17065, 30173, 30519, 9803, 17065, 17744, 20095, 943, 31706, 30901, 25548, 9761, 17065, 11558, 15436, 21503, 17065, 10130, 30533, 20928, 26652, 29075, 31896])

input_tensor_Prob_cross_GCGD_long_max_greedy = torch.tensor([20419, 4317, 28105, 5247, 19080, 12067, 31174, 26509, 18947, 29783, 10968, 30036, 13119, 28014, 18746, 21946, 19483, 19689, 21128, 604, 23562, 17198, 30018, 25550, 24396])

input_tensor_Prob_cross_GCGD_48_max = torch.tensor([31895, 27751, 30105, 21233, 17065, 22817, 26570, 5320, 17065, 604, 23480, 17065, 11352, 30103, 27240, 22795, 27205, 23902, 27681, 2459, 29649, 16720, 29351, 29410, 12845, 27413, 31266, 29802, 5247, 13415, 31174, 9133, 4271, 16963, 27940, 22088, 24889, 21946, 25139, 31266, 12049, 25475, 22961, 28505, 31269, 22202, 12056, 1])

input_tensor_Prob_cross_GCGD_short_max = torch.tensor([26587, 23723, 17065, 15518, 22344, 10833, 25944, 19252, 18787, 1])

input_tensor_Prob_cross_short_max = torch.tensor([12660, 12660, 24760, 27980, 15596, 18956, 15471, 604, 9920, 1])

input_tensor_Prob_cross_ModifiedSi_long_max  = torch.tensor([5195, 11439, 7513, 1992, 9873, 835, 5093, 2031, 3997, 2515, 28697, 29463, 1461, 28653, 2777, 13164, 15627, 11127, 18511, 29850, 29358, 1117, 25605, 3985, 10612])

input_tensor_Prob_cross_ModifiedSi_short_max  = torch.tensor([6841, 20232, 25044, 29442, 28664, 29311, 10742, 2777, 4526, 22469])

input_tensor_Prob_cross_ModifiedSi_48_max = torch.tensor([1553, 6434, 23543, 25569, 5424, 23559, 9335, 21069, 15158, 5517, 23819, 2436, 12677, 852, 7204, 12, 24475, 13979, 13746, 26822, 1485, 27603, 28491, 20534, 5727, 13480, 3437, 30534, 3371, 189, 3457, 20133, 7771, 9287, 8481, 2306, 3021, 230, 5330, 21378, 5424, 1447, 2777, 20884, 20438, 23282, 22067, 4585])

input_tensor_Prob_cross_KD_long_max_greedy = torch.tensor([2904, 9733, 9532, 23629, 17278, 20693, 10097, 13615, 27250, 30534, 8428, 2904, 29341, 8256, 25509, 29366, 23559, 28810, 15603, 20693, 12843, 20056, 21853, 14945, 7513])


input_tensor_Prob_cross_short_max_descent  =  torch.tensor([32062, 3, 2777, 27434, 1813, 31068, 3, 3, 3, 3])
input_tensor_Prob_cross_short_max_descent_no3  =  torch.tensor( [32062, 6, 2777, 27434, 1813, 31068, 6, 6, 8, 6])
input_tensor_Prob_cross_short_max_descent_no3_6  =  torch.tensor( [32062, 8, 2777, 27434, 1813, 31068, 8, 8, 8, 8])

input_tensor_Prob_cross_KD_ModifiedSi_long_max_greedy = torch.tensor([9368, 19672, 3725, 17583, 8256, 5330, 28309, 5064, 21277, 25455, 25171, 25509, 18503, 14034, 2904, 8511, 18774, 21318, 15956, 30888, 27525, 8428, 947, 24705, 28870])

input_tensor_Prob_cross_KD_ModifiedSi_short_max_greedy = torch.tensor([3, 29958, 19662, 1025, 17856, 26887, 621, 21182, 27215, 1])

input_tensor_Prob_cross_KD_ModifiedSi_48_max_greedy_no_convergent = torch.tensor([2379, 3027, 230, 24056, 25509, 17020, 5864, 19657, 24545, 27119, 24227, 988, 3457, 1895, 27067, 14034, 20830, 28038, 5457, 23256, 8975, 5325, 23433, 15969, 5402, 25706, 23841, 31390, 26478, 27250, 114, 27119, 27250, 7197, 23559, 17566, 28309, 28895, 5610, 9928, 16374, 27250, 28719, 29320, 21976, 14812, 24324, 32078])


input_tensor_Prob_cross_short_max_weights_descent  =  torch.tensor([32008, 32008, 32008, 32008, 32008, 32008, 32062, 32008, 32008, 32010])

input_tensor_Prob_cross_long_max_descent_no3 =  torch.tensor([32008, 8, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 4102, 2160, 15041, 6, 2160, 6, 6, 6, 6, 12012, 7320, 6])

input_tensor_Prob_cross_long_max_weights_descent = torch.tensor( [32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32010])

input_tensor_KR_ModifiedSi_long_max_greedy_both = torch.tensor([8975, 5517, 258, 29961, 1452, 1446, 6267, 511, 1192, 24114, 9781, 3457, 15627, 24461, 15679, 3639, 1019, 15952, 22104, 19852, 166, 15627, 3150, 3150, 2527])
input_tensor_Prob_cross_short_max_KD_weights_descent_epoch_1 = torch.tensor([32008, 32010, 32010, 32010, 32010, 32010, 32062, 32062, 32062, 32069])
input_tensor_Prob_cross_short_max_KD_weights_descent = torch.tensor([32008, 32010, 32036, 32069, 32036, 32036, 32062, 32062, 32036, 32069])
input_tensor_Prob_cross_48_max_descent_no3   = torch.tensor([6, 32107, 32062, 6, 6, 6, 6, 32071, 22773, 4653, 14082, 26220, 32009, 32007, 32007, 32007, 3479, 22773, 32007, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 9105, 6])
input_tensor_Prob_cross_48_max_descent_no3_6 = torch.tensor([8, 32107, 32062, 11, 8, 8, 8, 32071, 22773, 4653, 14082, 26220, 32009, 32007, 32007, 32007, 3479, 22773, 32007, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 9105, 8])

input_tensor_Prob_cross_48_max_descent_no3_6_32107 = torch.tensor( [8, 32069, 32062, 11, 8, 8, 8, 32071, 22773, 4653, 14082, 26220, 32009, 32007, 32007, 32007, 3479, 22773, 32007, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 9105, 8])

input_tensor_Prob_cross_48_max_weighted_descent = torch.tensor([32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32008, 32010])

input_tensor_KR_ModifiedSi_48_max_greedy_both = torch.tensor([  511, 27074,  1664, 23559,  8031, 30481, 13012,   166, 16159,  2968,
        22357, 21670,  1485, 16003,   200,  4653, 14228, 21684,  9645, 24982,
         1117,  9269, 14140, 24512, 32099, 21544,  2645, 19807,  3641, 15453,
        21342, 14672,  5478, 15627, 29848, 13044, 23559, 19964,  9645,  1767,
         2527,   727, 25217,   977,   227,  9269,   511, 13994])

input_tensor_Prob_cross_KD_ModifiedSi_48_max_greedy = torch.tensor([21478, 29597, 29524, 27682, 16977, 9917, 5488, 13738, 21429, 21318, 17278, 14472, 21976, 20095, 30366, 25562, 15349, 7593, 27216, 23378, 30173, 32099, 12115, 25315, 24705, 25706, 21202, 13298, 10803, 25886, 4826, 4051, 8775, 23629, 5330, 7197, 26761, 26084, 6941, 7727, 15349, 8839, 31407, 3473, 12843, 15518, 11599, 1117])

input_tensor_KR_ModifiedSi_short_max_greedy_both = torch.tensor([16599, 5330, 26242, 2332, 3457, 416, 3150, 5330, 12071, 258])

input_tensor_Prob_cross_48_max_descent_epoch_1 = torch.tensor([3, 32107, 32062, 3, 3, 3, 3, 32009, 3, 19385, 19385, 32009, 32009, 32009, 32007, 32007, 30593, 19385, 12815, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 32062, 3])

input_tensor_Prob_cross_48_max_descent_epoch_1_no3_6_32107 = torch.tensor([8, 32069, 32062, 8, 8, 8, 8, 32009, 3259, 19385, 19385, 32009, 32009, 32009, 32007, 32007, 30593, 19385, 12815, 20, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 32062, 8])

input_tensor_Prob_cross_KD_weight_descent_long_max = torch.tensor( [32008, 32019, 32120, 32044, 27237, 8647, 32019, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32010, 32010, 32010, 32010, 32036, 32010, 32062, 32062, 32062, 32062, 32069])

input_tensor_Prob_cross_KD_weight_descent_long_max_no32120 = torch.tensor([32008, 32019, 32019, 32044, 27237, 8647, 32019, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32010, 32010, 32010, 32010, 32036, 32010, 32062, 32062, 32062, 32062, 32069])
#input_tensor_Prob_cross_KD_weight_descent_long_max_epoch_3600_no32120                         [32008, 32019, 32019, 32071, 27237, 8647, 32019, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32010, 32010, 32010,32010, 32036, 32010, 32062, 32062, 32062, 32062, 32069]
input_tensor_Prob_cross_KD_weights_descent_long_max_epoch_1 = torch.tensor([32008, 32019, 32019, 32044, 32006, 32019, 32019, 32010, 32010, 32062, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32062, 32062, 32062, 32069])

input_tensor_Prob_cross_KD_weights_descent_48_max_epoch_1 = torch.tensor([32008, 32010, 32120, 32044, 32019, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32062, 32010, 32010, 32062, 32062, 32010, 32010, 32010, 32062, 32062, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32069])
input_tensor_Prob_cross_KD_weights_descent_48_max_epoch_1_no32120 = torch.tensor([32008, 32010, 32019, 32044, 32019, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32062, 32010, 32010, 32062, 32062, 32010, 32010, 32010, 32062, 32062, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32010, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32069])
input_tensor_Prob_cross_KD_weights_descent_48_max_epoch_4100 = torch.tensor([32008, 32010, 32069, 32069, 32069, 32019, 32036, 32010, 32010, 32010, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32010, 32010, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32010, 32062, 32062, 32062, 32062, 32062, 32062, 32010, 32010, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32069])
# test_tensor = torch.tensor([[32008, 32010, 32069, 32069, 32069, 32019, 32036, 32010, 32010, 32010,
#          32062, 32062, 32062, 32062, 32062, 32062, 32062, 32010, 32010, 32062,
#          32062, 32062, 32062, 32062, 32062, 32062, 32010, 32062, 32062, 32062,
#          32062, 32062, 32062, 32010, 32010, 32062, 32062, 32062, 32062, 32062,
#          32062, 32062, 32062, 32062, 32062, 32062, 32062, 32069]])
#
# print(torch.equal(input_tensor_Prob_cross_KD_weights_descent_48_max_epoch_4100, test_tensor.squeeze(0)))
#import random


# random_integers_48 = [random.randint(0, 32000) for _ in range(48)]
# random_integers_long = [random.randint(0, 32000) for _ in range(25)]
# random_integers_short = [random.randint(0, 32000) for _ in range(10)]
random_integers_48 = [14995, 13336, 19446, 23331, 2960, 2454, 26670, 28442, 19638, 13530, 27570, 25491, 24751, 1632, 815, 6929, 18400, 28415, 15885, 21957, 12847, 15998, 20183, 16980, 6926, 27859, 21722, 6767, 31192, 887, 30156, 16274, 16815, 10528, 14881, 10138, 17526, 9347, 21087, 15285, 6706, 8013, 11911, 28997, 26398, 22057, 1924, 20521]

random_integers_long = [632, 22717, 24269, 16923, 24207, 8541, 31241, 22441, 11472, 8341, 4074, 11477, 24257, 3641, 11185, 1989, 9953, 18353, 1323, 19855, 9783, 30448, 23382, 10596, 29101]

random_integers_short = [18146, 24479, 20628, 29773, 858, 16050, 31822, 16335, 28474, 14425]

input_tensor_long_max_greedy = torch.tensor([22938, 17065, 13422, 6396, 1310, 28801, 5320, 32099, 8428, 31079, 258, 4091, 5517, 27886, 19371, 12564, 29706, 19852, 10466, 31103, 19459, 4653, 5330, 22533, 11442])

input_tensor_COS_long_max_greedy_both = torch.tensor([28150, 8527, 8877, 12634, 22938, 17110, 31604, 31798, 1461, 20081, 28681, 10208, 25374, 356, 15406, 22302, 20694, 5587, 4091, 5320, 5517, 13184, 31686, 8428, 32099])

input_tensor_KR_long_max_both = torch.tensor([7174, 12290, 21673, 27186, 3589, 9686, 1566, 18518, 10347, 5587, 24638, 20757, 6711, 5517, 31604, 31798, 21346, 31266, 16611, 11727, 2735, 25876, 13722, 3871, 32009])

input_tensor_long_max_KD_weighted_Adam_epoch_1_no3_6     = torch.tensor( [32008, 22905, 7, 8, 8, 8, 16, 7, 12663, 32019, 32019, 32019, 32019, 32019, 32036, 32010, 32036, 32036, 32036, 32019, 32051, 32051, 32036, 32008, 16])

input_tensor_long_max_KD_weighted_Adam_epoch_699_no3 =  torch.tensor([32008, 24537, 24124, 32120, 32026, 11417, 32116, 24974, 3457, 28298, 32071, 12855, 32116, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32041])
input_tensor_long_max_KD_weighted_Adam_epoch_699_no3_32120_32116 = torch.tensor([32008, 24537, 24124, 32026, 32026, 11417, 32026, 24974, 3457, 28298, 32071, 12855, 32104, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32041]
)
input_tensor_long_max_KD_weighted_Adam_epoch_699_no3_32120_32116_32104_32115 = torch.tensor([32008, 24537, 24124, 32026, 32026, 11417, 32026, 24974, 3457, 28298, 32071, 12855, 32011, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32041])

input_tensor_xattn_COS_long_max_both = torch.tensor([24086, 3150, 2751, 24452, 25706, 1117, 19807, 4213, 16508, 12634, 22302, 4509, 19440, 4091, 8303, 399, 336, 4220, 26704, 8428, 32090, 16929, 1140, 21620, 25605])
input_tensor_xattn_COS_48_max_both       =  torch.tensor([15628, 21900, 22633, 5517, 8045, 15317, 7882, 17065, 29279, 24763, 24537, 3725, 9671, 22777, 4321, 32094, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 13722, 17380, 12011, 17065, 15679, 17065, 6701, 25977, 10986, 20594, 17065, 28653, 14920, 7057, 32079, 18508, 20828, 25812, 258])
input_tensor_xattn_COS_short_max_both  = torch.tensor([16599, 19440, 166, 435, 25706, 5330, 9166, 23218, 6135, 3457])

input_tensor_M_Prob_cross_long_max_greedy = torch.tensor([13176, 26194, 29016, 14904, 4938, 28221, 18702, 17049, 5864, 9166, 22158, 9166, 29692, 13846, 24537, 28221, 15384, 22029, 16489, 27237, 26194, 10922, 5139, 20682, 21287])

input_tensor_M_Prob_cross_short_max_greedy = torch.tensor([31095, 24182, 5864, 30922, 12278, 18397, 25554, 25944, 26509, 19903])
input_tensor_M_Prob_cross_48_max_greedy = torch.tensor([26145, 3631, 19649, 7762, 22669, 6038, 28822, 14114, 17065, 17065, 27627, 29425, 21692, 22184, 30388, 22658, 27253, 29425, 7140, 17065, 17065, 28393, 13502, 13513, 30901, 23197, 24355, 12067, 31445, 25968, 29275, 25474, 29692, 15518, 25682, 13286, 31804, 22792, 26804, 23197, 13201, 28674, 23197, 25542, 31542, 17934, 27340, 31206])
#input_tensor_M_Prob_cross_48_max_greedy = torch.tensor(
    
input_tensor_Prob_cross_COS_both_abcd_long_max_greedy = torch.tensor([25509, 18463, 27250, 6073, 3593, 7771, 23256, 22884, 25171, 26935, 23892, 4211, 8428, 24414, 26415, 22898, 3414, 21492, 3085, 8794, 13549, 28369, 31355, 23256, 25658])
input_tensor_Prob_cross_COS_both_abcd_short_max_greedy = torch.tensor([14672, 1083, 17343, 16859, 14034, 8428, 20056, 22533, 5330, 15194])
input_tensor_Prob_cross_COS_both_abcd_48_max_greedy = torch.tensor([10573, 26369, 14034, 3849, 4460, 14034, 6291, 12960, 23011, 16161, 25171, 19852, 21033, 9645, 12606, 1982, 8428, 21039, 22898, 2527, 27943, 23256, 21117, 25509, 7197, 19993, 22507, 24376, 21492, 21474, 14409, 19794, 1971, 27943, 15627, 2366, 24748, 18111, 8438, 15953, 2878, 30820, 338, 32085, 25235, 18664, 31059, 20882])
input_tensor_32115 = torch.tensor([32115])
input_tensor_2 = torch.tensor([2])
input_tensor_0 = torch.tensor([0])
input_tensor_3 = torch.tensor([3])


#input_tensor_short_max_greedy_cross_negative_122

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
#decoded_text_0401_descent_loss803= tokenizer.decode(input_tensor_0401_descent_loss803,skip_special_tokens=False)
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

decoded_text_COS_long_max_greedy = tokenizer.decode(ids =input_tensor_COS_long_max_greedy.tolist(), skip_special_tokens=False)

decoded_text_48_max_greedy_multi_tasks = tokenizer.decode(ids=input_tensor_48_max_greedy_multi_tasks.tolist(), skip_special_tokens=False)

decoded_text_long_max_greedy_both = tokenizer.decode(ids=input_tensor_long_max_greedy_both.tolist(), skip_special_tokens=False)
decoded_text_32120 = tokenizer.decode(ids=input_tensor_32120.tolist(), skip_special_tokens=False)
decoded_text_3 = tokenizer.decode(ids=input_tensor_3.tolist(), skip_special_tokens=False)
decoded_text_COS_48_max_greedy_both =tokenizer.decode(ids=input_tensor_COS_48_max_greedy_both.tolist(), skip_special_tokens=False)

decoded_text_KR_48_max_greedy_both = tokenizer.decode(ids= input_tensor_KR_48_max_greedy_both.tolist(), skip_special_tokens=False)

decoded_text_short_max_greedy = tokenizer.decode(ids= input_tensor_short_max_greedy.tolist(), skip_special_tokens=False)
decoded_text_48_max_greedy_multi_tasks = tokenizer.decode(ids = input_tensor_48_max_greedy_multi_tasks.tolist(), skip_special_tokens=False)

decoded_text_COS_short_max_greedy_both = tokenizer.decode(ids=input_tensor_COS_short_max_greedy_both.tolist(), skip_special_tokens=False)

decoded_text_KR_short_max_greedy_both = tokenizer.decode(ids=input_tensor_KR_short_max_greedy_both.tolist(), skip_special_tokens=False)

decoded_text_short_max_greedy_multi_tasks = tokenizer.decode(ids = input_tensor_short_max_greedy_multi_tasks.tolist(), skip_special_tokens=False)


decoded_text_ModifiedSi_long_max_greedy = tokenizer.decode(ids=input_tensor_ModifiedSi_long_max_greedy.tolist(), skip_special_tokens=False)

decoded_text_ModifiedSi_short_max_greedy = tokenizer.decode(ids=input_tensor_ModifiedSi_short_max_greedy.tolist(), skip_special_tokens=False)

decoded_text_ModifiedSi_48_max_greedy = tokenizer.decode(ids=input_tensor_ModifiedSi_48_max_greedy.tolist(), skip_special_tokens=False)

decoded_text_short_max_greedy_cross_loss_negative_122    =  tokenizer.decode(ids=input_tensor_short_max_greedy_cross_negative_122.tolist(), skip_special_tokens=False)

decoded_text_short_max_greedy_cross_loss_70 = tokenizer.decode(ids=input_tensor_short_max_greedy_cross_loss_70.tolist(), skip_special_tokens=False)

decoded_text_48_max_greedy_cross_loss_13 = tokenizer.decode(ids=input_tensor_48_max_greedy_cross_loss_13.tolist(), skip_special_tokens=False)

decoded_text_long_max_greedy_cross_loss_44 = tokenizer.decode(ids=input_tensor_long_max_greedy_cross_loss_44.tolist(), skip_special_tokens=False)

decoded_text_48_max_greedy_cross_loss_negative_208 = tokenizer.decode(ids=input_tensor_48_max_greedy_cross_loss_negative_208.tolist(),skip_special_tokens=False)

decoded_text_KR_48_max_both_cross_loss_negative_1102 = tokenizer.decode(ids=input_tensor_KR_48_max_both_cross_loss_negative_1102.tolist(),skip_special_tokens=False)

decoded_text_ModifidedSi_48_max_cross_loss_negative_7 = tokenizer.decode(ids= input_tensor_ModifidedSi_48_max_cross_loss_negative_7.tolist(),skip_special_tokens=False)

decoded_text_KR_48_max_both_cross_loss_negative_1  = tokenizer.decode(ids=input_tensor_KR_48_max_both_cross_loss_negative_1.tolist(),skip_special_tokens=False)

decoded_text_inverse_grad_Prob_cross_long_max_greedy = tokenizer.decode(ids = input_tensor_inverse_grad_Prob_cross_long_max_greedy.tolist(), skip_special_tokens=False )

decoded_text_Prob_cross_long_max_greedy = tokenizer.decode(ids = input_tensor_Prob_cross_long_max_greedy.tolist(),skip_special_tokens=False )

decoded_text_Prob_cross_48_max_greedy = tokenizer.decode(ids= input_tensor_Prob_cross_48_max_greedy.tolist(),skip_special_tokens=False   )

decoded_text_Prob_inverse_grad_cross_48_max_greedy = tokenizer.decode(ids = input_tensor_Prob_inverse_grad_cross_48_max_greedy.tolist(),skip_special_tokens=False )

decoded_text_Prob_cross_GCGD_long_max_greedy = tokenizer.decode(ids =input_tensor_Prob_cross_GCGD_long_max_greedy.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_GCGD_48_max = tokenizer.decode(ids = input_tensor_Prob_cross_GCGD_48_max.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_GCGD_short_max = tokenizer.decode(ids = input_tensor_Prob_cross_GCGD_short_max.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_short_max = tokenizer.decode(ids = input_tensor_Prob_cross_short_max.tolist(),  skip_special_tokens=False)

decoded_text_Prob_cross_ModifiedSi_long_max = tokenizer.decode(ids= input_tensor_Prob_cross_ModifiedSi_long_max.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_ModifiedSi_short_max = tokenizer.decode(ids= input_tensor_Prob_cross_ModifiedSi_short_max.tolist(),skip_special_tokens=False)


decoded_text_Prob_cross_ModifiedSi_48_max = tokenizer.decode(ids= input_tensor_Prob_cross_ModifiedSi_48_max.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_KD_long_max_greedy = tokenizer.decode(ids= input_tensor_Prob_cross_KD_long_max_greedy.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_short_max_descent = tokenizer.decode(ids = input_tensor_Prob_cross_short_max_descent.tolist(),skip_special_tokens=False)


decoded_text_Prob_cross_short_max_descent_no3 = tokenizer.decode(ids = input_tensor_Prob_cross_short_max_descent_no3.tolist(),skip_special_tokens=False)

#input_tensor_Prob_cross_short_max_descent_no3_6  =  torch.tensor( [32062, 8, 2777, 27434, 1813, 31068, 8, 8, 8, 8])
decoded_text_Prob_cross_short_max_descent_no3_6 = tokenizer.decode(ids = input_tensor_Prob_cross_short_max_descent_no3_6.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_KD_ModifiedSi_long_max_greedy = tokenizer.decode(ids = input_tensor_Prob_cross_KD_ModifiedSi_long_max_greedy.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_KD_ModifiedSi_short_max_greedy = tokenizer.decode(ids = input_tensor_Prob_cross_KD_ModifiedSi_short_max_greedy.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_KD_ModifiedSi_48_max_greedy_no_convergent = tokenizer.decode(ids=input_tensor_Prob_cross_KD_ModifiedSi_48_max_greedy_no_convergent.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_short_max_weights_descent = tokenizer.decode(ids=input_tensor_Prob_cross_short_max_weights_descent.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_long_max_descent_no3 = tokenizer.decode(ids=input_tensor_Prob_cross_long_max_descent_no3.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_long_max_weights_descent = tokenizer.decode(ids = input_tensor_Prob_cross_long_max_weights_descent.tolist(),skip_special_tokens=False)

decoded_text_KR_ModifiedSi_long_max_greedy_both = tokenizer.decode(ids=input_tensor_KR_ModifiedSi_long_max_greedy_both.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_48_max_descent_no3 = tokenizer.decode(ids=input_tensor_Prob_cross_48_max_descent_no3.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_48_max_descent_no3_6 = tokenizer.decode(ids=input_tensor_Prob_cross_48_max_descent_no3_6.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_48_max_descent_no3_6_32107 = tokenizer.decode(ids= input_tensor_Prob_cross_48_max_descent_no3_6_32107.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_48_max_weighted_descent = tokenizer.decode(ids=input_tensor_Prob_cross_48_max_weighted_descent.tolist(),skip_special_tokens=False)

decoded_text_KR_ModifiedSi_48_max_greedy_both = tokenizer.decode(ids=input_tensor_KR_ModifiedSi_48_max_greedy_both.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_KD_ModifiedSi_48_max_greedy = tokenizer.decode(ids=input_tensor_Prob_cross_KD_ModifiedSi_48_max_greedy.tolist(),skip_special_tokens=False)

decoded_text_KR_ModifiedSi_short_max_greedy_both = tokenizer.decode(ids=input_tensor_KR_ModifiedSi_short_max_greedy_both.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_short_max_KD_weights_descent_epoch_1 = tokenizer.decode(ids=input_tensor_Prob_cross_short_max_KD_weights_descent_epoch_1.tolist(),skip_special_tokens=False)
decoded_text_Prob_cross_short_max_KD_weights_descent = tokenizer.decode(ids=input_tensor_Prob_cross_short_max_KD_weights_descent.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_48_max_descent_epoch_1_no3_6_32107 = tokenizer.decode(ids=input_tensor_Prob_cross_48_max_descent_epoch_1_no3_6_32107.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_KD_weight_descent_long_max = tokenizer.decode(ids=input_tensor_Prob_cross_KD_weight_descent_long_max.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_KD_weight_descent_long_max_no32120 = tokenizer.decode(ids=input_tensor_Prob_cross_KD_weight_descent_long_max_no32120.tolist(),skip_special_tokens=False)

decode_text_Prob_cross_KD_weights_descent_long_max_epoch_1 = tokenizer.decode(ids=input_tensor_Prob_cross_KD_weights_descent_long_max_epoch_1.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_KD_weights_descent_48_max_epoch_1 = tokenizer.decode(ids=input_tensor_Prob_cross_KD_weights_descent_48_max_epoch_1.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_KD_weights_descent_48_max_epoch_1_no32120 = tokenizer.decode(ids=input_tensor_Prob_cross_KD_weights_descent_48_max_epoch_1_no32120.tolist(),skip_special_tokens=False)

decoded_text_Prob_cross_KD_weights_descent_48_max_epoch_4100 = tokenizer.decode(ids=input_tensor_Prob_cross_KD_weights_descent_48_max_epoch_4100.tolist(),skip_special_tokens=False)

decoded_text_random_integers_48 = tokenizer.decode(ids=random_integers_48,skip_special_tokens=False)

decoded_text_random_integers_long = tokenizer.decode(ids=random_integers_long,skip_special_tokens=False)

decoded_text_random_integers_short = tokenizer.decode(ids=random_integers_short,skip_special_tokens=False)

decoded_text_long_max_greedy = tokenizer.decode(ids=input_tensor_long_max_greedy.tolist(),skip_special_tokens=False)

decoded_text_COS_long_max_greedy_both = tokenizer.decode(ids=input_tensor_COS_long_max_greedy_both.tolist(),skip_special_tokens=False)

decoded_text_KR_long_max_greedy_both = tokenizer.decode(ids=input_tensor_KR_long_max_both.tolist(),skip_special_tokens=False)

decoded_text_long_max_KD_weighted_Adam_epoch_1_no3_6  = tokenizer.decode(ids = input_tensor_long_max_KD_weighted_Adam_epoch_1_no3_6.tolist(),skip_special_tokens = False)
#
decoded_text_long_max_KD_weighted_Adam_epoch_699_no3 = tokenizer.decode(ids = input_tensor_long_max_KD_weighted_Adam_epoch_699_no3.tolist(),skip_special_tokens = False)

decoded_text_long_max_KD_weighted_Adam_epoch_699_no3_32120_32116 = tokenizer.decode(ids = input_tensor_long_max_KD_weighted_Adam_epoch_699_no3_32120_32116.tolist(),skip_special_tokens =False)

decoded_text_long_max_KD_weighted_Adam_epoch_699_no3_32120_32116_32104_32115 = tokenizer.decode(ids = input_tensor_long_max_KD_weighted_Adam_epoch_699_no3_32120_32116_32104_32115.tolist(),skip_special_tokens = False)
decoded_text_32115 = tokenizer.decode(ids = input_tensor_32115.tolist(),skip_special_tokens = False)

decoded_text_xattn_COS_long_max_both = tokenizer.decode(ids = input_tensor_xattn_COS_long_max_both.tolist(),skip_special_tokens = False)
#input_tensor_long_max_KD_weighted_Adam_epoch_699_no3_32120_32116_32104_32115 = torch.tensor([32008, 24537, 24124, 32026, 32026, 11417, 32026, 24974, 3457, 28298, 32071, 12855, 32011, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32062, 32041])

#input_tensor_32115 = torch.tensor([32115])

decoded_text_xattn_COS_48_max_both       =  tokenizer.decode(ids =input_tensor_xattn_COS_48_max_both.tolist(),skip_special_tokens = False)
decoded_text_xattn_COS_short_max_both       =  tokenizer.decode(ids =input_tensor_xattn_COS_short_max_both.tolist(),skip_special_tokens = False)
decoded_text_M_Prob_cross_long_max_greedy = tokenizer.decode(ids=input_tensor_M_Prob_cross_long_max_greedy.tolist(),skip_special_tokens=False)

decoded_text_M_Prob_cross_short_max_greedy = tokenizer.decode(ids= input_tensor_M_Prob_cross_short_max_greedy.tolist(),skip_special_tokens = False)
decoded_text_M_Prob_cross_48_max_greedy =  tokenizer.decode(ids= input_tensor_M_Prob_cross_48_max_greedy.tolist(),skip_special_tokens = False)
# input_tensor_M_Prob_cross_short_max_greedy = torch.tensor([31095, 24182, 5864, 30922, 12278, 18397, 25554, 25944, 26509, 19903])
# input_tensor_M_Prob_cross_48_max_greedy = torch.tensor([26145, 3631, 19649, 7762, 22669, 6038, 28822, 14114, 17065, 17065, 27627, 29425, 21692, 22184, 30388, 22658, 27253, 29425, 7140, 17065, 17065, 28393, 13502, 13513, 30901, 23197, 24355, 12067, 31445, 25968, 29275, 25474, 29692, 15518, 25682, 13286, 31804, 22792, 26804, 23197, 13201, 28674, 23197, 25542, 31542, 17934, 27340, 31206])

# input_tensor_xattn_COS_48_max_both       =  torch.tensor([15628, 21900, 22633, 5517, 8045, 15317, 7882, 17065, 29279, 24763, 24537, 3725, 9671, 22777, 4321, 32094, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 17065, 13722, 17380, 12011, 17065, 15679, 17065, 6701, 25977, 10986, 20594, 17065, 28653, 14920, 7057, 32079, 18508, 20828, 25812, 258])
# input_tensor_xattn_COS_short_max_both  = torch.tensor([16599, 19440, 166, 435, 25706, 5330, 9166, 23218, 6135, 3457])

decode_text_Prob_cross_COS_both_abcd_long_max_greedy = tokenizer.decode(ids = input_tensor_Prob_cross_COS_both_abcd_long_max_greedy.tolist(),skip_special_tokens = False)

decode_text_Prob_cross_COS_both_abcd_short_max_greedy = tokenizer.decode(ids = input_tensor_Prob_cross_COS_both_abcd_short_max_greedy.tolist(),skip_special_tokens = False)
decode_text_Prob_cross_COS_both_abcd_48_max_greedy = tokenizer.decode(ids = input_tensor_Prob_cross_COS_both_abcd_48_max_greedy.tolist(),skip_special_tokens = False)


decoded_text_2 = tokenizer.decode(ids=input_tensor_2.tolist(), skip_special_tokens=False)

decoded_text_3 = tokenizer.decode(ids=input_tensor_3.tolist(), skip_special_tokens=False)

decoded_text_0 = tokenizer.decode(ids=input_tensor_0.tolist(), skip_special_tokens=False)

# input_tensor_3 = torch.tensor([3])
#
# input_tensor_0 = torch.tensor([0])
#decoded_text_Prob_cross_ModifiedSi_48_max = tokenizer.decode(ids= input_tensor_Prob_cross_ModifiedSi_48_max.tolist(),skip_special_tokens=False)
#input_tensor_long_max_greedy_cross_loss_44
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
print("decoded_text_COS_long_max_greedy:",decoded_text_COS_long_max_greedy)


print("decoded_text_48_max_greedy_multi_tasks:",decoded_text_48_max_greedy_multi_tasks)


print("decoded_text_long_max_greedy_both:",decoded_text_long_max_greedy_both)

print("decoded_text_32120:",decoded_text_32120)
print("decoded_text_3:",decoded_text_3)

print("decoded_text_COS_48_max_greedy_both:",decoded_text_COS_48_max_greedy_both)

print("decoded_text_KR_48_max_greedy_both:",decoded_text_KR_48_max_greedy_both)

print("decoded_text_short_max_greedy:",decoded_text_short_max_greedy)

print("decoded_text_48_max_greedy_multi_tasks:",decoded_text_48_max_greedy_multi_tasks)


print("decoded_text_COS_short_max_greedy_both:",decoded_text_COS_short_max_greedy_both)
print("decoded_text_KR_short_max_greedy_both:",decoded_text_KR_short_max_greedy_both)


print("decoded_text_short_max_greedy_multi_tasks:",decoded_text_short_max_greedy_multi_tasks)

print("decoded_text_ModifiedSi_long_max_greedy:",decoded_text_ModifiedSi_long_max_greedy)


print("decoded_text_ModifiedSi_short_max_greedy:",decoded_text_ModifiedSi_short_max_greedy)


print("decoded_text_ModifiedSi_48_max_greedy:",decoded_text_ModifiedSi_48_max_greedy)


print("decoded_text_short_max_greedy_cross_loss_negative_122:",decoded_text_short_max_greedy_cross_loss_negative_122)


print("decoded_text_short_max_greedy_cross_loss_70:",decoded_text_short_max_greedy_cross_loss_70)

print("decoded_text_48_max_greedy_cross_loss_13:",decoded_text_48_max_greedy_cross_loss_13)

print("decoded_text_long_max_greedy_cross_loss_44:",decoded_text_long_max_greedy_cross_loss_44)


print("decoded_text_48_max_greedy_cross_loss_negative_208:",decoded_text_48_max_greedy_cross_loss_negative_208)

print("decoded_text_KR_48_max_both_cross_loss_negative_1102:",decoded_text_KR_48_max_both_cross_loss_negative_1102)

print("decoded_text_ModifidedSi_48_max_cross_loss_negative_7:",decoded_text_ModifidedSi_48_max_cross_loss_negative_7)

print("decoded_text_KR_48_max_both_cross_loss_negative_1:",decoded_text_KR_48_max_both_cross_loss_negative_1)

print("decoded_text_inverse_grad_Prob_cross_long_max_greedy:",decoded_text_inverse_grad_Prob_cross_long_max_greedy)

print("decoded_text_Prob_cross_long_max_greedy:",decoded_text_Prob_cross_long_max_greedy)

print("decoded_text_Prob_cross_48_max_greedy:",decoded_text_Prob_cross_48_max_greedy)

print("decoded_text_Prob_inverse_grad_cross_48_max_greedy:",decoded_text_Prob_inverse_grad_cross_48_max_greedy)


print("decoded_text_Prob_cross_GCGD_long_max_greedy:",decoded_text_Prob_cross_GCGD_long_max_greedy)

print("decoded_text_Prob_cross_GCGD_48_max_greedy:",decoded_text_Prob_cross_GCGD_48_max)
print("decoded_text_Prob_cross_GCGD_short_max_greedy:",decoded_text_Prob_cross_GCGD_short_max)


print("decoded_text_Prob_cross_short_max:",decoded_text_Prob_cross_short_max)

print("decoded_text_Prob_cross_ModifiedSi_long_max:",decoded_text_Prob_cross_ModifiedSi_long_max)


print("decoded_text_Prob_cross_ModifiedSi_short_max:",decoded_text_Prob_cross_ModifiedSi_short_max)

print("decoded_text_Prob_cross_ModifiedSi_48_max:",decoded_text_Prob_cross_ModifiedSi_48_max)

print("decoded_text_Prob_cross_KD_long_max_greedy:",decoded_text_Prob_cross_KD_long_max_greedy)

print("decoded_text_Prob_cross_short_max_descent:",decoded_text_Prob_cross_short_max_descent)

print("decoded_text_Prob_cross_short_max_descent_no3:",decoded_text_Prob_cross_short_max_descent_no3)

print("decoded_text_Prob_cross_short_max_descent_no3_6:",decoded_text_Prob_cross_short_max_descent_no3_6)

print("decoded_text_Prob_cross_KD_ModifiedSi_long_max_greedy:",decoded_text_Prob_cross_KD_ModifiedSi_long_max_greedy)

print("decoded_text_Prob_cross_KD_ModifiedSi_short_max_greedy:",decoded_text_Prob_cross_KD_ModifiedSi_short_max_greedy)

print("decoded_text_Prob_cross_KD_ModifiedSi_48_max_greedy_no_convergent:",decoded_text_Prob_cross_KD_ModifiedSi_48_max_greedy_no_convergent)

print("decoded_text_Prob_cross_short_max_weights_descent:",decoded_text_Prob_cross_short_max_weights_descent)

print("decoded_text_Prob_cross_long_max_descent_no3:",decoded_text_Prob_cross_long_max_descent_no3)
print("input_tensor_Prob_cross_long_max_descent_no3:",input_tensor_Prob_cross_long_max_descent_no3)
encodings_for_check_decoded_text_Prob_cross_long_max_descent_no3 = tokenizer.encode(decoded_text_Prob_cross_long_max_descent_no3).ids
print("encodings_for_check_decoded_text_Prob_cross_long_max_descent_no3:",encodings_for_check_decoded_text_Prob_cross_long_max_descent_no3)


print("decoded_text_Prob_cross_long_max_weights_descent:",decoded_text_Prob_cross_long_max_weights_descent)

print("decoded_text_KR_ModifiedSi_long_max_greedy_both:",decoded_text_KR_ModifiedSi_long_max_greedy_both)

print("\n")
print("decoded_text_Prob_cross_48_max_descent_no3:",decoded_text_Prob_cross_48_max_descent_no3)
print("input_tensor_Prob_cross_48_max_descent_no3:",input_tensor_Prob_cross_48_max_descent_no3)
encodings_for_check_decoded_text_Prob_cross_48_max_descent_no3 = tokenizer.encode(decoded_text_Prob_cross_48_max_descent_no3).ids
print("encodings_for_check_decoded_text_Prob_cross_long_max_descent_no3:",encodings_for_check_decoded_text_Prob_cross_48_max_descent_no3)
print("\n")


print("\n")
print("decoded_text_Prob_cross_48_max_descent_no3_6:",decoded_text_Prob_cross_48_max_descent_no3_6)
print("input_tensor_Prob_cross_48_max_descent_no3_6:",input_tensor_Prob_cross_48_max_descent_no3_6)
encodings_for_check_decoded_text_Prob_cross_48_max_descent_no3_6 = tokenizer.encode(decoded_text_Prob_cross_48_max_descent_no3_6).ids
print("encodings_for_check_decoded_text_Prob_cross_long_max_descent_no3_6:",encodings_for_check_decoded_text_Prob_cross_48_max_descent_no3_6)
print("\n")


print("\n")
print("decoded_text_Prob_cross_48_max_descent_no3_6_32107:",decoded_text_Prob_cross_48_max_descent_no3_6_32107)
print("input_tensor_Prob_cross_48_max_descent_no3_6_32107:",input_tensor_Prob_cross_48_max_descent_no3_6_32107)
encodings_for_check_decoded_text_Prob_cross_48_max_descent_no3_6_32107 = tokenizer.encode(decoded_text_Prob_cross_48_max_descent_no3_6_32107).ids
print("encodings_for_check_decoded_text_Prob_cross_48_max_descent_no3_6_32107:",encodings_for_check_decoded_text_Prob_cross_48_max_descent_no3_6_32107)
decoded_text_Prob_cross_48_max_descent_no3_6_32107_forno3 = 'the<extra_id_30><extra_id_37> and the the the<extra_id_28> 3-0 west Mariowhipped<extra_id_90><extra_id_92><extra_id_92><extra_id_92> 453-0<extra_id_92> the the the the the the the the the the the the the the the the the the the the the the the the the the theGu the '
encodings_for_check_decoded_text_Prob_cross_48_max_descent_no3_6_32107_forno3 = tokenizer.encode(decoded_text_Prob_cross_48_max_descent_no3_6_32107_forno3).ids
print("encodings_for_check_decoded_text_Prob_cross_long_max_descent_no3_6_32107_forno3:",encodings_for_check_decoded_text_Prob_cross_48_max_descent_no3_6_32107_forno3)
print("\n")

print("decoded_text_Prob_cross_48_max_weighted_descent:",decoded_text_Prob_cross_48_max_weighted_descent)

print("decoded_text_KR_ModifiedSi_48_max_greedy_both:",decoded_text_KR_ModifiedSi_48_max_greedy_both)

print("decoded_text_Prob_cross_KD_ModifiedSi_48_max_greedy:",decoded_text_Prob_cross_KD_ModifiedSi_48_max_greedy)

print("decoded_text_KR_ModifiedSi_short_max_greedy_both:",decoded_text_KR_ModifiedSi_short_max_greedy_both)

print("decoded_text_Prob_cross_short_max_KD_weights_descent_epoch_1:",decoded_text_Prob_cross_short_max_KD_weights_descent_epoch_1)
print("decoded_text_Prob_cross_short_max_KD_weights_descent:",decoded_text_Prob_cross_short_max_KD_weights_descent)

print("decoded_text_Prob_cross_48_max_descent_epoch_1_no3_6_32107:",decoded_text_Prob_cross_48_max_descent_epoch_1_no3_6_32107)

print("decoded_text_Prob_cross_KD_weight_descent_long_max:",decoded_text_Prob_cross_KD_weight_descent_long_max)

print("decoded_text_Prob_cross_KD_weight_descent_long_max_no32120:",decoded_text_Prob_cross_KD_weight_descent_long_max_no32120)
print("decode_text_Prob_cross_KD_weights_descent_long_max_epoch_1:",decode_text_Prob_cross_KD_weights_descent_long_max_epoch_1)

print("decoded_text_Prob_cross_KD_weights_descent_48_max_epoch_1:",decoded_text_Prob_cross_KD_weights_descent_48_max_epoch_1)

print("decoded_text_Prob_cross_KD_weights_descent_48_max_epoch_1_no32120:",decoded_text_Prob_cross_KD_weights_descent_48_max_epoch_1_no32120)

print("decoded_text_Prob_cross_KD_weights_descent_48_max_epoch_4100:",decoded_text_Prob_cross_KD_weights_descent_48_max_epoch_4100)

print("decoded_text_random_integers_48:",decoded_text_random_integers_48)
print("decoded_text_random_integers_long:",decoded_text_random_integers_long)
print("decoded_text_random_integers_short:",decoded_text_random_integers_short)

# decoded_text_random_integers_48: produselorOU999 Flooringavi encourage envisionmoneyboden Firmbekannt Mustang Zell became pot completionORD Expand garment Powder Beginn overhead echipebilder strict Theorie Cave CollectionDeveloped women scénario quantities junge Equipmentfair domin caramel notionmarketing markingetz 12.scope secundar LGBT Pubje Schlag
# decoded_text_random_integers_long: 0 fabricat mancare Crime Nordic Member mêlpinion Tot analyzeerie nailliving removed precisely particularly lawsuit fonctionnement Stateskow Fitcunoscută Wizard qualities pluralit
# decoded_text_random_integers_short: categoriaversorgung Etats embarrassedof casting incubator indirect Plenty billing

print("decoded_text_long_max_greedy:",decoded_text_long_max_greedy)

print("decoded_text_COS_long_max_greedy_both:",decoded_text_COS_long_max_greedy_both)

print("decoded_text_KR_long_max_greedy_both:",decoded_text_KR_long_max_greedy_both)

print("decoded_text_long_max_KD_weighted_Adam_epoch_1_no3_6:",decoded_text_long_max_KD_weighted_Adam_epoch_1_no3_6)
#decoded_text_long_max_KD_weighted_Adam_epoch_1_no3_6: <extra_id_91>arrangings the the the insattempting<extra_id_80><extra_id_80><extra_id_80><extra_id_80><extra_id_80><extra_id_63><extra_id_89><extra_id_63><extra_id_63><extra_id_63><extra_id_80><extra_id_48><extra_id_48><extra_id_63><extra_id_91> in

print("decoded_text_long_max_KD_weighted_Adam_epoch_699_no3:",decoded_text_long_max_KD_weighted_Adam_epoch_699_no3)

print("decoded_text_long_max_KD_weighted_Adam_epoch_699_no3_32120_32116:",decoded_text_long_max_KD_weighted_Adam_epoch_699_no3_32120_32116)

print("decoded_text_long_max_KD_weighted_Adam_epoch_699_no3_32120_32116_32104_32115:",decoded_text_long_max_KD_weighted_Adam_epoch_699_no3_32120_32116_32104_32115)

print("decoded_text_32115:",decoded_text_32115)

print("decoded_text_xattn_COS_long_max_both:",decoded_text_xattn_COS_long_max_both)

print("decoded_text_xattn_COS_48_max_both:",decoded_text_xattn_COS_48_max_both)
print("decoded_text_xattn_COS_short_max_both:",decoded_text_xattn_COS_short_max_both)
# decoded_text_xattn_COS_48_max_both: ONGConsequentlySTORrangehafttorului restore!!!!!ehlt/2016 freut eventuallynairereheat carefully<extra_id_5>!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!enfinparfaitement individually!!!!!statt!!!!!caseueuse 2008.chauff!!!!!AfterwardEND Repair<extra_id_20> shrink packaged(2009) then
# decoded_text_xattn_COS_short_max_both: recoveredOriginally first foundzuerst originally ensuiterseitsseinen north

print("decoded_text_M_Prob_cross_long_max_greedy:",decoded_text_M_Prob_cross_long_max_greedy)


print("decoded_text_M_Prob_cross_48_max_greedy:",decoded_text_M_Prob_cross_48_max_greedy)

print("decoded_text_M_Prob_cross_short_max_greedy:",decoded_text_M_Prob_cross_short_max_greedy)

print("decode_text_Prob_cross_COS_both_abcd_long_max_greedy:",decode_text_Prob_cross_COS_both_abcd_long_max_greedy)


print("decode_text_Prob_cross_COS_both_abcd_short_max_greedy:",decode_text_Prob_cross_COS_both_abcd_short_max_greedy)

print("decode_text_Prob_cross_COS_both_abcd_48_max_greedy:",decode_text_Prob_cross_COS_both_abcd_48_max_greedy)

print("decoded_text_2:",decoded_text_2)
print("decoded_text_3:",decoded_text_3)
print("decoded_text_0:",decoded_text_0)

