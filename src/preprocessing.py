"""
Preprocessing corpus berita teknologi Indonesia untuk Tugas 2 IR.

Tahapan:
1. Case folding
2. Normalisasi teks
3. Tokenisasi
4. Stopword removal
5. Stemming menggunakan Sastrawi
6. Data cleaning dan deduplikasi

Jalankan dari folder tugas2_ir:
    pip install -r requirements.txt
    python src/preprocessing.py
"""

from pathlib import Path
from functools import lru_cache
import html
import re
import unicodedata

import pandas as pd
from tqdm import tqdm

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory


# ============================================================
# 1. KONFIGURASI
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "dataset_crawling_ir.csv"
OUTPUT = ROOT / "data" / "dataset_preprocessed.csv"

# Inisialisasi Sastrawi satu kali.
stemmer = StemmerFactory().create_stemmer()

# Regex tokenisasi.
TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


# ============================================================
# 2. STOPWORD BAHASA INDONESIA
# ============================================================

STOPWORDS_ID = set("""
ada adalah adanya adapun agak agaknya agar akan akankah akhirnya aku akulah
anda andalah antar antara antaranya apa apaan apabila apakah apalagi apatah
artinya asal asalkan atas atau ataupun awal awalnya bagaimana bagaimanakah
bagaimanapun bagi bahkan bahwa beberapa begini beginian begini begitu
begitukah begitulah begitupun bekerja belakang belakangan belum belumlah
benar benarkah benarlah berada berakhir berakhirlah berakhirnya berkata
berkehendak berkeinginan berkenaan berlainan berlalu berlangsung berlebihan
bersama bersama-sama beserta betulkah biasa biasanya bila bilakah bisa
bisakah bolehlah boleh bolehkah buat bukan bukankah bukanlah bukannya cuma
dahulu dalam dan dapat dari daripada dekat demi demikian demikianlah dengan
di dia dialah dini diri dirinya disini disinilah dong dulu dimana
dimungkinkan dipastikan ditambahkan dll dsb dua empat enggak entah entahlah
guna hadapan hampir hanya hanyalah hari harus haruslah harusnya hendak
hendaklah hendaknya hingga ia ialah ibarat ingin inginkah inginkan ini
inikah inilah itu itukah itulah jadi jadilah jadinya jangan jangankan
janganlah jauh jawab jelas jelaslah jelasnya jika jikalau juga justru
kala kalau kami kamilah kamu kamulah kan kapan kapankah kapanpun karena
karenanya ke keadaan kebetulan kecil kedua keduanya keinginan kelamaan
kelihatan kelihatannya kelima keluar kembali kemudian kemungkinan
kenapa kepada kepadanya ketika khusus khususnya kini kinilah kira kiranya
kita kitalah kok kurang lagi lagian lah lain lainnya lalu lama lamanya
lanjut lanjutnya lebih lewat lima luar macam maka makanya makin malah
mampu mampukah mana manakala manalagi masa masalah masalahnya masih
masihkah masihlah masing masing-masing mau maupun melainkan melakukan
melalui melihat melihatnya memang memastikan memberi memberikan membuat
memungkinkan memerlukan memihak meminta memintakan memiliki memisalkan
memperbuat mempergunakan memperkirakan memperlihatkan mempersiapkan
mempunyai memulai menaiki menambahkan menandaskan menanti menantikan
menanya menanyai menanyakan mendapat mendapatkan mendatang mendatangi
mendatangkan menegaskan mengakhiri mengatakan mengatakannya mengenai
mengerjakan mengetahui menggunakan menghendaki menginginkan mengira
mengucapkan mengungkapkan menjadi menjawab menjelaskan menuju menunjuk
menurut menuturkan menyampaikan menyangkut menyatakan menyebut menyebutkan
menyeluruh menyiapkan merasa mereka merekalah merupakan meski meskipun
meyakini meyakinkan minta mirip misal misalkan misalnya mula mulanya
mungkin mungkinkah nah naik namun nanti nantinya nyaris oleh olehnya
pada padahal padanya paling panjang pantas para pasti pastilah penting
pentingnya pernah pula pun punya rupanya saat saatnya saja sajalah saling
sama sama-sama sambil sampai sampai-sampai sana sangat sangatlah satu
saya sayalah se sebab sebabnya sebagai sebagaimana sebagainya sebagian
sebaik sebaik-baiknya sebaiknya sebaliknya sebanyak sebelum sebelumnya
sebenarnya seberapa sebesar sebetulnya sebut sebutlah sekitar sekitarnya
sekalian sekaligus sekalipun sekarang sekaranglah sekiranya sekadar
sekecil sekurang-kurangnya selaku selalu selama selama-lamanya selamanya
selanjutnya seluruh seluruhnya semakin semampu semampunya semasa semasih
semata semata-mata semestinya semisal semisalnya sempat semua semoga
sendiri sendirian sendirinya seolah seolah-olah seorang sepanjang
sepantasnya seperlunya seperti sepertinya sepihak seraya sering seringnya
serta serta-merta sesuai sesudah sesudahnya setelah setempat setengah
seterusnya setiap siap siapakah siapapun sini sinilah sesuatu sesuatunya
suatu sudah sudahkah sudahlah supaya tadi tadinya takut tak takkan tanpa
tapi tambah tambahnya tampak tampaknya tandas tanya tanyakan tanyanya
tegas tegasnya telah tentu tentulah tentunya terasa terbanyak terdahulu
terdapat terdiri terhadap terhadapnya teringat terjadi terjadilah
terjadinya terkira terlalu terlebih termasuk ternyata tersampaikan
tersebut tersebutlah tertentu tertuju terutama tetap tetapi tiap tiba
tiba-tiba tidak tidakkah tidaklah tiga tinggi toh tunjuk turut tutur
tuturnya ucap ucapnya ujar ujarnya umum umumnya ungkap ungkapnya untuk
usai waduh wah wahai waktu waktunya walau walaupun wong yaitu yakni yang
""".split())


# ============================================================
# 3. NORMALISASI TEKS
# ============================================================

def normalize_text(value):
    """
    Case folding dan normalisasi teks.
    """

    if pd.isna(value):
        return ""

    text = html.unescape(str(value))

    # Normalisasi Unicode.
    text = unicodedata.normalize("NFKC", text)

    # Case folding.
    text = text.lower()

    # Menghapus URL.
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    # Menghapus email.
    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b",
        " ",
        text
    )

    # Menghapus karakter selain huruf, angka, dan spasi.
    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    # Menghapus whitespace berlebih.
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ============================================================
# 4. TOKENISASI DAN STOPWORD REMOVAL
# ============================================================

def tokenize_and_remove_stopwords(value):
    """
    Tokenisasi dan penghapusan stopword.
    """

    normalized = normalize_text(value)

    tokens = TOKEN_RE.findall(normalized)

    # Stopword removal.
    tokens = [
        token
        for token in tokens
        if token not in STOPWORDS_ID
    ]

    return tokens


# ============================================================
# 5. STEMMING DENGAN CACHE
# ============================================================

@lru_cache(maxsize=100_000)
def stem_word(word):
    """
    Stemming satu kata.
    Hasil disimpan dalam cache agar kata yang sama
    tidak perlu diproses berulang kali.
    """

    return stemmer.stem(word)


def preprocess_text(value):
    """
    Pipeline preprocessing lengkap.
    """

    tokens = tokenize_and_remove_stopwords(value)

    # Stemming menggunakan cache.
    stemmed_tokens = [
        stem_word(token)
        for token in tokens
    ]

    return " ".join(
        token for token in stemmed_tokens if token
    )


# ============================================================
# 6. MAIN PROGRAM
# ============================================================

def main():

    print("\n======================================")
    print(" PREPROCESSING DATASET BERITA TEKNOLOGI")
    print("======================================\n")

    # Memeriksa dataset.
    if not INPUT.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {INPUT}\n"
            "Pastikan dataset berada di folder data."
        )

    # Membaca dataset.
    df = pd.read_csv(INPUT)

    required_columns = [
        "doc_id",
        "title",
        "url",
        "content",
        "crawl_date"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Kolom wajib tidak ditemukan: {missing_columns}"
        )

    # Statistik awal.
    initial_count = len(df)

    print("=== AUDIT DATASET ===")
    print(f"Jumlah dokumen awal : {initial_count}")

    print("\nMissing values:")
    print(df[required_columns].isna().sum())

    # Membersihkan nilai kosong.
    for col in required_columns:
        df[col] = (
            df[col]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    # Menghapus dokumen tanpa informasi penting.
    df = df[
        (df["doc_id"] != "") &
        (df["title"] != "") &
        (df["url"] != "") &
        (df["content"] != "")
    ].copy()

    after_missing = len(df)

    # Menghapus duplikasi.
    duplicate_url = df.duplicated(
        subset=["url"]
    ).sum()

    duplicate_id = df.duplicated(
        subset=["doc_id"]
    ).sum()

    df = df.drop_duplicates(
        subset="url",
        keep="first"
    )

    df = df.drop_duplicates(
        subset="doc_id",
        keep="first"
    ).copy()

    final_count = len(df)

    print("\n=== DATA CLEANING ===")
    print(f"Duplikat URL awal : {duplicate_url}")
    print(f"Duplikat ID awal  : {duplicate_id}")
    print(f"Dokumen awal      : {initial_count}")
    print(f"Setelah cleaning  : {final_count}")
    print(f"Dokumen terbuang  : {initial_count - final_count}")

    # ========================================================
    # PREPROCESSING JUDUL
    # ========================================================

    print("\n=== PREPROCESSING JUDUL ===")

    df["title_preprocessed"] = [
        preprocess_text(text)
        for text in tqdm(
            df["title"],
            desc="Memproses judul"
        )
    ]

    # ========================================================
    # PREPROCESSING KONTEN
    # ========================================================

    print("\n=== PREPROCESSING KONTEN ===")

    df["content_preprocessed"] = [
        preprocess_text(text)
        for text in tqdm(
            df["content"],
            desc="Memproses konten"
        )
    ]

    # ========================================================
    # GABUNGAN TEKS
    # ========================================================

    df["text_preprocessed"] = (
        df["title_preprocessed"] + " " +
        df["content_preprocessed"]
    ).str.strip()

    # Membuat folder output jika belum ada.
    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Menyimpan hasil.
    df.to_csv(
        OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # HASIL
    # ========================================================

    print("\n======================================")
    print("       PREPROCESSING SELESAI")
    print("======================================")

    print(f"Dokumen awal       : {initial_count}")
    print(f"Dokumen akhir      : {final_count}")
    print(f"Dokumen terbuang   : {initial_count - final_count}")

    print(f"\nJumlah kata unik yang distemming: {stem_word.cache_info().currsize}")

    print(f"\nFile tersimpan:")
    print(OUTPUT)

    # Contoh hasil.
    if not df.empty:

        sample = df.iloc[0]

        print("\n=== CONTOH HASIL PREPROCESSING ===")

        print("\nJudul asli:")
        print(sample["title"])

        print("\nJudul setelah preprocessing:")
        print(sample["title_preprocessed"])

        print("\nKonten asli (300 karakter):")
        print(sample["content"][:300])

        print("\nKonten setelah preprocessing (300 karakter):")
        print(sample["content_preprocessed"][:300])

    print("\n======================================")
    print("STATUS: BERHASIL")
    print("======================================")


if __name__ == "__main__":
    main()