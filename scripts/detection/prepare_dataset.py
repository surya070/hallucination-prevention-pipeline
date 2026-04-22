import pandas as pd

#load dataset
file_path = "data/raw/halu-eval-dialogue.parquet"

print("Loading dataset...")

df = pd.read_parquet(file_path)

print("Dataset loaded successfully!")
print("Columns available:", df.columns)
print("Total rows:", len(df))

#keep req columns
df = df[["dialogue_history", "right_response", "hallucinated_response"]]


#reduce dataset size
df = df.sample(2000, random_state=42).reset_index(drop=True)
df["prompt_id"] = df.index  # stable integer ID 0..1999

#labelled data
data = []

print("Processing rows...")

for _, row in df.iterrows():

    prompt = row["dialogue_history"]

    # Correct response (label = 0)
    data.append({
        "prompt_id": row["prompt_id"],
        "prompt": prompt,
        "response": row["right_response"],
        "label": 0
    })

    # Hallucinated response (label = 1)
    data.append({
        "prompt_id": row["prompt_id"],
        "prompt": prompt,
        "response": row["hallucinated_response"],
        "label": 1
    })


#final dataframe
final_df = pd.DataFrame(data)

print("Final dataset created!")
print("Total samples:", len(final_df))

#save dataset
output_path = "data/processed/final_dataset.csv"

final_df.to_csv(output_path, index=False)

print(f"Saved to: {output_path}")
print(final_df.head())