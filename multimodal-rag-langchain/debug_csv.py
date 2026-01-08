import pandas as pd
import os

file_path = 'data/results.csv'
if not os.path.exists(file_path):
    print(f"File not found: {file_path}")
    exit(1)

try:
    df = pd.read_csv(file_path, delimiter='|')
    df.columns = [col.strip() for col in df.columns]
    
    # Print columns
    print(f"Columns: {df.columns.tolist()}")
    
    if 'comment_number' in df.columns:
         df['comment_number'] = df['comment_number'].astype(str).str.strip()
         df = df[df['comment_number'] == '0']
    
    target_img = '3375134059.jpg'
    row = df[df['image_name'] == target_img]
    
    if not row.empty:
        comment = row.iloc[0]['comment']
        print(f"DEBUG_COMMENT_START\n{comment}\nDEBUG_COMMENT_END")
        print(f"Raw Row: {row.iloc[0].values}")
    else:
        print(f"Image {target_img} not found")

except Exception as e:
    print(f"Error: {e}")
