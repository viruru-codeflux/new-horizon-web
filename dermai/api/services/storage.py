import os
from supabase import create_client, Client

class SupabaseStorageService:
    def __init__(self):
        self.client: Client = create_client(
            os.environ['SUPABASE_URL'],
            os.environ['SUPABASE_SERVICE_KEY']
        )

    def upload_image(self, file_bytes: bytes, path: str) -> str:
        self.client.storage.from_("skin-images").upload(
            path, file_bytes,
            file_options={"content-type": "image/jpeg", "upsert": "true"}
        )
        return self.get_public_url(path)

    def get_public_url(self, path: str) -> str:
        return self.client.storage.from_("skin-images").get_public_url(path)

    def delete_image(self, path: str):
        self.client.storage.from_("skin-images").remove([path])

    def upload_heatmap(self, file_bytes: bytes, analysis_id: str) -> str:
        path = f"heatmaps/{analysis_id}.png"
        self.client.storage.from_("skin-images").upload(
            path, file_bytes,
            file_options={"content-type": "image/png", "upsert": "true"}
        )
        return self.get_public_url(path)
