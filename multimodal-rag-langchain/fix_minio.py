from minio import Minio
from app.config import MINIO_ENDPOINT, MINIO_ACCESS_KEY, MINIO_SECRET_KEY, MINIO_BUCKET
import os

print(f"Connecting to MinIO at {MINIO_ENDPOINT}...")
client = Minio(
    MINIO_ENDPOINT,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=False
)

try:
    if not client.bucket_exists(MINIO_BUCKET):
        print(f"Bucket '{MINIO_BUCKET}' does not exist. Attempting to create...")
        try:
            client.make_bucket(MINIO_BUCKET)
            print("Bucket created successfully.")
        except Exception as e:
            print(f"Failed to create bucket: {e}")
            # If creation fails (e.g. because directory exists), we proceed
    else:
        print(f"Bucket '{MINIO_BUCKET}' already exists.")

    print("Listing objects in bucket...")
    objects = list(client.list_objects(MINIO_BUCKET, recursive=True))
    print(f"Found {len(objects)} objects.")
    
    if len(objects) == 0:
        print("\nNOTE: The bucket is empty via API.")
        print("This confirms that MinIO Server does not automatically ingest existing local files without metadata.")
        print("To see files in MinIO, they must be uploaded via the API.")
    
except Exception as e:
    print(f"Error: {e}")
