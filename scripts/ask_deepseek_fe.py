import requests, json
resp = requests.post('http://localhost:29001/v1/chat/completions', json={
    'model': 'DeepSeek-V4-Flash',
    'messages': [
        {'role': 'system', 'content': 'You are a Kaggle/AFAC competition expert. Output Python code only, no explanations.'},
        {'role': 'user', 'content': 'AFAC recommendation task: 40000 train users, 10000 test users, 0% overlap. Each user has exactly 1 interaction. 235 target items out of 2156 catalog. Item features (i_cat_01/02/03, i_bucket_01) are extremely coarse: 906 items share identical feature profile. 35.1% cold start users (empty history). Give me 3 feature engineering approaches: 1) How to use LLM to generate semantic item embeddings from raw features 2) How to build a item-item similarity graph from sequence co-occurrence 3) How to build user group preference profiles for cold start. Return short Python code snippets for each. English only.'}
    ],
    'temperature': 0.1,
    'max_tokens': 2048,
}, timeout=120)
data = resp.json()
with open('scripts/deepseek_ideas.txt', 'w') as f:
    f.write(data['choices'][0]['message']['content'])
print('Done')
