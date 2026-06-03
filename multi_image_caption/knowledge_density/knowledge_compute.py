import json

def compute_stats(jsonl_path, n=None):
    total_fact_count = 0
    total_true_fact_count = 0
    total_abstract_count = 0
    data_count = 0

    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if n is not None and i >= n:
                break

            data = json.loads(line)

            # knowledge 可能是一个列表
            knowledge_list = data.get("knowledge", [])

            fact_count = 0
            true_fact_count = 0
            abstract_count = 0

            for item in knowledge_list:
                facts = item.get("Fact", [])
                abstracts = item.get("Abstract", [])

                fact_count += len(facts)
                abstract_count += len(abstracts)

                # for fact in facts:
                #     if fact.get("grounded") is True:
                #         true_fact_count += 1

            total_fact_count += fact_count
            total_true_fact_count += true_fact_count
            total_abstract_count += abstract_count
            data_count += 1

    if data_count == 0:
        return None

    return {
        "fact平均数量": total_fact_count / data_count,
        # "grounded为True的fact平均数量": total_true_fact_count / data_count,
        "abstract平均数量": total_abstract_count / data_count
    }


if __name__ == "__main__":

    x = 17000

    file_ori = "/home/user/workspace/codes/Caption_multi_images/VLM_struct/knowledge_density/knowledge/ori_vqa_and_caption0_k_llm.jsonl"
    # n = 20000
    n_ori = x
    print(f"读取{n}条数据")
    result = compute_stats(file_ori, n_ori)
    print(result)

    file_pair = "/home/user/workspace/codes/Caption_multi_images/VLM_struct/knowledge_density/knowledge/pairs_batch0_caption_k_llm.jsonl"
    n_pair = int(x*150379//144611)
    print(f"读取{n}条数据")
    result = compute_stats(file_pair, n_pair)
    print(result)

    file_interleaved = "/home/user/workspace/codes/Caption_multi_images/VLM_struct/knowledge_density/knowledge/batch0_group_interleave_k_llm.jsonl"
    n_interleaved = int(x*54304//144611)
    print(f"读取{n}条数据")
    result = compute_stats(file_interleaved, n_interleaved)
    print(result)

    # 原caption/vqa数据： {'fact平均数量': 13.3011, 'grounded为True的fact平均数量': 12.25315, 'abstract平均数量': 7.73485}
    # 图片对caption数据： {'fact平均数量': 12.203731307400107, 'grounded为True的fact平均数量': 12.121315574361686, 'abstract平均数量': 8.576910131268933}