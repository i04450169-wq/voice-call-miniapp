"""صفحة تقدم الطالب (Mini App) — بيانات موقّعة من البوت لخادم الميني آب.

المشكلة: قاعدة بيانات البوت على Pella، وخادم الميني آب على Railway،
ومفيش رابط عام للبوت يقدر الخادم يكلمه. الحل: البوت نفسه يجهّز بيانات
الطالب لحظة ما يفتح قسم «تقدمي» أو يكتب /mypage، ويوقّعها بـHMAC،
ويحطها في رابط زر الـMini App. الخادم يتحقق من التوقيع ومن initData
بتاع تيليجرام، وإن صاحب البيانات هو نفس اللي فاتح الصفحة، فمحدش يقدر
يعدّل نقطه أو يشوف صفحة غيره حتى لو شارك الرابط.

المفتاح: مشتق من BOT_TOKEN (موجود أصلًا في بيئة البوت والخادم)، فمفيش
متغير جديد مطلوب. لو اتضبط PROGRESS_SIGNING_SECRET في الناحيتين بنفس
القيمة بيُستخدم هو بدل الاشتقاق. مفيش أي سر مكتوب في الكود.

الملف ده بيتنشر في الناحيتين: مع البوت على Pella (بناء الرابط) ومع
miniapp_server.py على Railway (التحقق). مكتبة قياسية بس، من غير
telegram ولا flask، عشان يشتغل في البيئتين.
"""
import base64
import hashlib
import hmac
import json
import os
import time
from contextlib import closing

# عمر الرابط الموقّع: البيانات لقطة لحظية، والطالب يقدر يجددها بفتح
# القسم تاني. 12 ساعة تكفي أي زرار في رسالة قديمة من نفس اليوم.
PROGRESS_LINK_TTL_SECONDS = 12 * 60 * 60
_MAX_CERTIFICATES = 6
_MAX_SUBJECTS = 12


def _signing_secret(bot_token=None):
    override = os.getenv("PROGRESS_SIGNING_SECRET", "").strip()
    if override:
        return override.encode()
    token = (bot_token if bot_token is not None
             else os.getenv("BOT_TOKEN", "")).strip()
    if not token:
        return None
    return hmac.new(token.encode(), b"progress-page-v1",
                    hashlib.sha256).digest()


def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def sign_payload(payload: dict, bot_token=None):
    """(d, s) جاهزين للرابط، أو None لو مفيش مفتاح توقيع."""
    secret = _signing_secret(bot_token)
    if secret is None:
        return None
    body = json.dumps(payload, ensure_ascii=False,
                      separators=(",", ":")).encode("utf-8")
    d = _b64encode(body)
    s = hmac.new(secret, d.encode("ascii"), hashlib.sha256).hexdigest()
    return d, s


def verify_payload(d, s, bot_token=None, now=None):
    """البيانات لو التوقيع سليم ولسه ما انتهتش، غير كده None."""
    secret = _signing_secret(bot_token)
    if secret is None or not d or not s:
        return None
    expected = hmac.new(secret, str(d).encode("ascii", "ignore"),
                        hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, str(s)):
        return None
    try:
        payload = json.loads(_b64decode(str(d)).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("v") != 1:
        return None
    now = time.time() if now is None else now
    try:
        exp = float(payload.get("exp", 0))
    except (TypeError, ValueError):
        return None
    if exp < now:
        return None
    uid = payload.get("uid")
    if isinstance(uid, bool) or not isinstance(uid, int) or uid <= 0:
        return None
    return payload


def _table_exists(conn, name):
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (name,)).fetchone()
    return row is not None


def _row_value(row, key, default=0):
    if row is None:
        return default
    try:
        value = row[key]
    except (KeyError, IndexError, TypeError):
        return default
    return default if value is None else value


def build_progress_payload(conn, user_id, first_name="", username="",
                           theme="blue", now=None):
    """يجمع بيانات الطالب الحقيقية من قاعدة البوت في dict صغير للرابط.

    كل قسم محمي لوحده: جدول ناقص (طالب جديد / قاعدة قديمة) ما يوقعش
    الصفحة، بيطلع صفر/فاضي والصفحة تعرض حالة «لسه ما بدأتش».
    """
    user_id = int(user_id)
    now = time.time() if now is None else now
    payload = {
        "v": 1,
        "uid": user_id,
        "name": str(first_name or "")[:40],
        "username": str(username or "")[:32],
        "theme": theme if theme in (
            "blue", "orange", "purple", "green", "gold", "red") else "blue",
        "points": 0,
        "completed_exams": 0,
        "rank": None,
        "total_students": 0,
        "streak": {"current": 0, "longest": 0, "checkins": 0, "badges": []},
        "subjects": [],
        "avg_percent": None,
        "exams_count": 0,
        "certificates": [],
        "iat": int(now),
        "exp": int(now) + PROGRESS_LINK_TTL_SECONDS,
    }

    # الاسم من القاعدة لو اللي جاي من تيليجرام فاضي.
    if not payload["name"] and _table_exists(conn, "users"):
        row = conn.execute(
            "SELECT first_name, username FROM users WHERE user_id=?",
            (user_id,)).fetchone()
        if row:
            payload["name"] = str(_row_value(row, "first_name", ""))[:40]
            payload["username"] = str(_row_value(row, "username", ""))[:32]

    if _table_exists(conn, "users"):
        payload["total_students"] = int(conn.execute(
            "SELECT COUNT(*) FROM users").fetchone()[0] or 0)

    if _table_exists(conn, "study_points"):
        row = conn.execute(
            "SELECT points, completed_exams FROM study_points "
            "WHERE user_id=?", (user_id,)).fetchone()
        if row:
            payload["points"] = int(_row_value(row, "points"))
            payload["completed_exams"] = int(
                _row_value(row, "completed_exams"))
            payload["rank"] = int(conn.execute(
                "SELECT COUNT(*)+1 FROM study_points WHERE points > ?",
                (payload["points"],)).fetchone()[0])

    if _table_exists(conn, "study_streaks"):
        row = conn.execute(
            "SELECT current_streak, longest_streak, total_checkins, badges "
            "FROM study_streaks WHERE user_id=?", (user_id,)).fetchone()
        if row:
            badges = _row_value(row, "badges", "[]")
            try:
                badges = json.loads(badges) if isinstance(badges, str) else badges
            except ValueError:
                badges = []
            payload["streak"] = {
                "current": int(_row_value(row, "current_streak")),
                "longest": int(_row_value(row, "longest_streak")),
                "checkins": int(_row_value(row, "total_checkins")),
                "badges": [str(b)[:24] for b in (badges or [])][:8],
            }

    if _table_exists(conn, "study_scores"):
        rows = conn.execute(
            "SELECT subject, SUM(score) AS s, SUM(total) AS t, "
            "COUNT(*) AS n FROM study_scores WHERE user_id=? "
            "GROUP BY subject ORDER BY n DESC LIMIT ?",
            (user_id, _MAX_SUBJECTS)).fetchall()
        total_score = total_possible = exams = 0
        for row in rows:
            score = int(_row_value(row, "s"))
            total = int(_row_value(row, "t"))
            count = int(_row_value(row, "n"))
            total_score += score
            total_possible += total
            exams += count
            payload["subjects"].append({
                "name": str(_row_value(row, "subject", ""))[:40],
                "score": score,
                "total": total,
                "exams": count,
                "percent": round(score * 100 / total) if total else 0,
            })
        payload["exams_count"] = exams
        if total_possible:
            payload["avg_percent"] = round(
                total_score * 100 / total_possible)

    if _table_exists(conn, "study_certificates"):
        rows = conn.execute(
            "SELECT subject, score, total, code, created_at "
            "FROM study_certificates WHERE user_id=? "
            "ORDER BY id DESC LIMIT ?",
            (user_id, _MAX_CERTIFICATES)).fetchall()
        for row in rows:
            score = int(_row_value(row, "score"))
            total = int(_row_value(row, "total"))
            payload["certificates"].append({
                "subject": str(_row_value(row, "subject", ""))[:40],
                "score": score,
                "total": total,
                "percent": round(score * 100 / total) if total else 0,
                "code": str(_row_value(row, "code", ""))[:32],
                "date": str(_row_value(row, "created_at", ""))[:10],
            })

    return payload


def progress_page_url(connect_fn, user_id, first_name="", username="",
                      theme="blue"):
    """رابط صفحة التقدم الموقّع، أو None لو MINI_APP_URL مش مضبوط.

    connect_fn: دالة البوت اللي بتفتح قاعدة البيانات (shared.connect).
    """
    base = os.getenv("MINI_APP_URL", "").strip().rstrip("/")
    if not base.startswith("https://"):
        return None
    with closing(connect_fn()) as conn:
        payload = build_progress_payload(
            conn, user_id, first_name, username, theme)
    signed = sign_payload(payload)
    if signed is None:
        return None
    d, s = signed
    return f"{base}/progress?d={d}&s={s}"
