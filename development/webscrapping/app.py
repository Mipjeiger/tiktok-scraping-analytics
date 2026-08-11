import os
import time
import urllib.parse
import pandas as pd
from dotenv import load_dotenv
from apify_client import ApifyClient

# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

APIFY_API_TOKEN = os.getenv("APIFY_API_TOKEN")

if not APIFY_API_TOKEN:
    raise RuntimeError(
        "APIFY_API_TOKEN tidak ditemukan.\n"
        "Pastikan file .env berisi: APIFY_API_TOKEN=apify_api_xxxxxxxxx"
    )

ACTOR_ID = os.getenv("APIFY_ACTOR")  # apify/tiktok-scraper
TARGET_VIDEOS = 10_000
DELAY_SECONDS = 3

client = ApifyClient(APIFY_API_TOKEN)

# ============================================================
# SEARCH QUERIES
# ============================================================

SEARCH_QUERIES = [
    # Parfum
    "parfum", "parfume", "perfume", "fragrance", "parfum viral",
    "parfum indonesia", "parfum lokal", "parfum pria", "parfum wanita",
    "parfum murah", "parfum premium", "parfum terbaik", "rekomendasi parfum",
    "review parfum", "parfum tahan lama", "parfum aesthetic", "parfum favorit",
    "parfum untuk kerja", "parfum untuk date",
    
    # Vacation / Travel
    "vacation", "holiday", "travel", "traveling", "travel vlog",
    "vacation vlog", "holiday vlog", "travel destination", "vacation destination",
    "best vacation", "best travel destination", "travel recommendation",
    "vacation recommendation", "travel tips", "vacation tips", "travel guide",
    "beach vacation", "luxury vacation", "budget vacation", "solo travel",
    "couple vacation", "family vacation", "tropical vacation", "island vacation",
    "beautiful places", "places to visit"
]

# Create directories
os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def build_search_url(query: str) -> str:
    encoded_query = urllib.parse.quote_plus(query)
    return f"https://www.tiktok.com/search?q={encoded_query}"


def build_actor_input(query: str) -> dict:
    return {
        # FIX 1: Provide searchQueries instead of start_urls
        "searchQueries": [query],
        "resultsPerPage": 100,
        
        # Comments & Profiles
        "commentsPerPost": 0,
        "topLevelCommentsPerPost": 0,
        "maxRepliesPerComment": 0,
        "profileScrapeSections": ["videos"],
        "profileSorting": "popular",
        "maxFollowersPerProfile": 0,
        "maxFollowingPerProfile": 0,

        # Metadata
        "scrapeAdditionalAuthorMeta": True,
        "scrapeRelatedSearchWords": False,
        "scrapeRelatedVideos": False,

        # Search Filters
        "searchSection": "/video",
        "videoSearchDateFilter": "ALL_TIME",
        "videoSearchSorting": "MOST_RELEVANT",

        # Downloads OFF
        "shouldDownloadAvatars": False,
        "shouldDownloadCovers": False,
        "shouldDownloadMusicCovers": False,
        "shouldDownloadSlideshowImages": False,
        "shouldDownloadVideos": False,
        "excludePinnedPosts": False
    }


def find_video_id_column(df: pd.DataFrame) -> str | None:
    candidates = ["id", "video_id", "videoId", "aweme_id", "awemeId"]
    for column in candidates:
        if column in df.columns:
            return column
    return None


def classify_category(query: str) -> str:
    parfum_keywords = ["parfum", "parfume", "perfume", "fragrance"]
    query_lower = str(query).lower()
    return "parfum" if any(k in query_lower for k in parfum_keywords) else "vacation"


def extract_dataset_id(run_result) -> str | None:
    """FIX 2: Handles both dict and SDK Run object types safely."""
    if isinstance(run_result, dict):
        return run_result.get("defaultDatasetId")
    return getattr(
        run_result, 
        "default_dataset_id", 
        getattr(run_result, "defaultDatasetId", None)
    )

# ============================================================
# MAIN SCRAPER
# ============================================================

def main():
    all_items = []

    print("=" * 70)
    print("TIKTOK APIFY SCRAPER 🚀")
    print("=" * 70)
    print(f"Actor ID       : {ACTOR_ID}")
    print(f"Target videos  : {TARGET_VIDEOS:,}")
    print(f"Total queries  : {len(SEARCH_QUERIES)}\n")

    for index, query in enumerate(SEARCH_QUERIES, start=1):
        print("=" * 70)
        print(f"[{index}/{len(SEARCH_QUERIES)}] Scraping: {query}")
        print("=" * 70)

        search_url = build_search_url(query)
        run_input = build_actor_input(query)

        try:
            print("Starting Apify Actor...")
            run = client.actor(ACTOR_ID).call(run_input=run_input)

            if not run:
                print("Actor run did not return a response.")
                continue

            # Safe extraction of Dataset ID
            dataset_id = extract_dataset_id(run)

            if not dataset_id:
                print("defaultDatasetId not found.")
                continue

            print(f"Dataset ID: {dataset_id}")

            # Fetch dataset items
            dataset = client.dataset(dataset_id)
            items = dataset.list_items(limit=10_000).items

            print(f"Items collected: {len(items):,}")

            for item in items:
                item["search_query"] = query
                item["search_url"] = search_url
                item["apify_dataset_id"] = dataset_id

            all_items.extend(items)
            print(f"Total raw items: {len(all_items):,}")

        except Exception as error:
            print(f"\nERROR on query '{query}': {error}")
            print("Moving to next query...")
            continue

        # Check unique videos target count
        if all_items:
            temp_df = pd.DataFrame(all_items)
            id_column = find_video_id_column(temp_df)

            if id_column:
                unique_count = temp_df[id_column].dropna().nunique()
                print(f"Unique videos: {unique_count:,}")

                if unique_count >= TARGET_VIDEOS:
                    print("\n" + "=" * 70)
                    print("TARGET 10,000 UNIQUE VIDEOS REACHED 🎉")
                    print("=" * 70)
                    break

        print(f"Waiting {DELAY_SECONDS} seconds...")
        time.sleep(DELAY_SECONDS)

    if not all_items:
        raise RuntimeError("No data was successfully collected from Apify.")

    # Process and save final results
    df = pd.DataFrame(all_items)

    print("\n" + "=" * 70)
    print("DATA PROCESSING 📊")
    print("=" * 70)
    print(f"Rows    : {len(df):,}")
    print(f"Columns : {len(df.columns):,}")

    id_column = find_video_id_column(df)
    if id_column:
        before = len(df)
        df = df[df[id_column].notna()].drop_duplicates(subset=[id_column]).reset_index(drop=True)
        after = len(df)
        print(f"Deduplicated from {before:,} to {after:,} (Removed {before - after:,})")

    if "search_query" in df.columns:
        df["category"] = df["search_query"].apply(classify_category)

    # Save outputs
    csv_path = "data/raw/tiktok_raw.csv"
    parquet_path = "data/raw/tiktok_raw.parquet"

    df.to_csv(csv_path, index=False)
    df.to_parquet(parquet_path, index=False)

    print("\n" + "=" * 70)
    print("SUMMARY 📈")
    print("=" * 70)
    if "category" in df.columns:
        for cat, count in df["category"].value_counts().items():
            print(f"{cat:15s}: {count:,}")

    print(f"\nFinal Unique Videos: {len(df):,}")
    print(f"CSV Saved     : {csv_path}")
    print(f"Parquet Saved : {parquet_path}")
    print("\nSCRAPING COMPLETED ✅")


if __name__ == "__main__":
    main()