# 判断列表（target_list）是否为另一个列表的子集
def is_subset(target_list, source_list):
    for item in target_list:
        if item not in source_list:
            return False
    return True

