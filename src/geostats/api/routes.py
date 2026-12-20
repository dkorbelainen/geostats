import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from urllib.parse import quote as _url_quote

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request
from fastapi.responses import RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from markupsafe import Markup
from sqlalchemy import func, select, text, true
from sqlalchemy.orm import Session, aliased

from geostats.api.deps import get_db, get_geo_client, get_rating_cutoff
from geostats.api.schemas import (
    ForecastResponse,
    HealthResponse,
    SearchResultItem,
    SeriesResponse,
)
from geostats.client import GeoClient
from geostats.models import Account, AccountAnomaly, PlayerMatch, RatingSnapshot
from geostats.stats.aggregates import summarize_profile
from geostats.stats.anomalies import CONFIDENCE_DISPLAY_THRESHOLD
from geostats.stats.forecast import ForecastResult, forecast_rating
from geostats.stats.series import get_series

router = APIRouter()

_templates_dir = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=_templates_dir)

_ID_RE = re.compile(r"^[A-Za-z0-9]{20,24}$")
_URL_RE = re.compile(r"geoguessr\.com/user/([A-Za-z0-9]{20,24})")


def parse_user_id(value: str) -> str:
    value = value.strip()
    m = _URL_RE.search(value)
    if m:
        return m.group(1)
    if _ID_RE.match(value):
        return value
    raise LookupError(f"invalid user id or url: {value!r}")


def _slug_base(nick: str) -> str:
    s = re.sub(r"[^a-zа-яё0-9_]", "", nick.lower().replace(" ", "_"))
    return s.strip("_")


def _assign_slug(db: Session, account: Account) -> None:
    base = _slug_base(account.nick)
    if not base:
        return
    slug = base
    n = 2
    while (
        db.query(Account).filter(Account.slug == slug, Account.id != account.id).first()
        is not None
    ):
        slug = f"{base}_{n}"
        n += 1
    account.slug = slug


def _fmt_rating(v: object) -> str:
    if not isinstance(v, int):
        return "—"
    return f"{v:,}".replace(",", " ")


def _fmt_delta(v: object) -> str:
    if not isinstance(v, int):
        return "—"
    if v > 0:
        return f"+{v}"
    if v < 0:
        return f"−{abs(v)}"
    return "—"


def _fmt_rank(v: object) -> str:
    if not isinstance(v, int):
        return "—"
    return f"#{v}"


_CC_LEN = 2
_SECS_MINUTE = 60
_SECS_HOUR = 3600
_SECS_DAY = 86400


_ZZ_GLOBE = "🌎"


def _country_flag(code: object) -> str:
    if not isinstance(code, str) or len(code) != _CC_LEN:
        return ""
    if code.upper() == "ZZ":
        return _ZZ_GLOBE
    return "".join(chr(0x1F1E6 - 65 + ord(c.upper())) for c in code)


def _flag_img(code: object) -> Markup:
    if not isinstance(code, str) or len(code) != _CC_LEN:
        return Markup("")
    if code.upper() == "ZZ":
        return Markup(_ZZ_GLOBE)
    cc = code.lower()
    return Markup(f'<img class="flag-img" src="https://flagcdn.com/{cc}.svg" alt="{code.upper()}">')


def _time_ago(dt: object) -> str:
    if not isinstance(dt, datetime):
        return "unknown"
    now = datetime.now(tz=UTC)
    diff = int((now - dt).total_seconds())
    if diff < _SECS_MINUTE:
        return "just now"
    if diff < _SECS_HOUR:
        return f"{diff // _SECS_MINUTE}m ago"
    if diff < _SECS_DAY:
        return f"{diff // _SECS_HOUR}h ago"
    return f"{diff // _SECS_DAY}d ago"


_ANOMALY_LABELS: dict[str, str] = {
    "peak_rating": "Peak rating",
    "mean_rating": "Average rating",
    "rating_volatility": "Rating volatility",
    "rating_delta": "Rating growth",
    "peak_win_streak": "Peak win streak",
    "mean_guessed_first_rate": "Guess speed",
    "winrate": "Win rate",
    "mean_avg_guess_distance_km": "Average distance",
    "rating_efficiency": "Rating efficiency",
    "streak_efficiency": "Streak efficiency",
    "log_games_played": "Games played",
    "account_level": "Account level",
    "rating_per_level": "Rating-to-level",
}


def _anomaly_view(row: AccountAnomaly | None) -> dict[str, object] | None:
    if row is None or row.confidence_pct < CONFIDENCE_DISPLAY_THRESHOLD:
        return None
    drivers: list[dict[str, str]] = []
    pairs = [(row.driver_1_feature, row.driver_1_z),
             (row.driver_2_feature, row.driver_2_z)]
    for feature, z in pairs:
        if feature is None or z is None:
            continue
        drivers.append({
            "feature": feature,
            "label": _ANOMALY_LABELS.get(feature, feature),
            "direction": "up" if z > 0 else "down",
        })
    return {"confidence_pct": row.confidence_pct, "drivers": drivers}


async def resolve_profile(
    value: str, db: Session, client: GeoClient
) -> tuple[str, str | None]:
    value = value.strip()
    m = _URL_RE.search(value)
    if m:
        return m.group(1), None
    if _ID_RE.match(value):
        return value, None
    account = (
        db.query(Account).filter(func.lower(Account.nick) == value.lower()).first()
    )
    if account is not None:
        return account.id, None
    try:
        results = await client.search_user(value)
    except Exception:
        raise LookupError("Search unavailable, try a profile URL") from None
    if not results:
        raise LookupError(f'No player found for "{value}"')
    first = results[0]
    return first.user_id, first.nick


_LB_MODE_FIELDS = {
    "overall": (RatingSnapshot.rating,        RatingSnapshot.position_overall),
    "moving":  (RatingSnapshot.rating_moving, RatingSnapshot.position_moving),
    "nomove":  (RatingSnapshot.rating_nomove, RatingSnapshot.position_nomove),
    "nmpz":    (RatingSnapshot.rating_nmpz,   RatingSnapshot.position_nmpz),
}

templates.env.filters["url_path"] = lambda v: _url_quote(str(v), safe="")
templates.env.filters["fmt_rating"] = _fmt_rating
templates.env.filters["fmt_delta"] = _fmt_delta
templates.env.filters["fmt_rank"] = _fmt_rank
templates.env.filters["country_flag"] = _country_flag
templates.env.filters["flag_img"] = _flag_img
templates.env.filters["time_ago"] = _time_ago
templates.env.globals["getattr"] = getattr


_LB_VALID_LIMITS = frozenset({25, 100, 250, 500})


@router.get("/leaderboard")
async def leaderboard(
    request: Request,
    mode: Literal["overall", "moving", "nomove", "nmpz"] = Query(default="overall"),
    limit: int = Query(default=100, ge=1),
    country: str | None = Query(default=None),
    era: Literal["current", "legacy"] = Query(default="current"),
    cutoff: datetime = Depends(get_rating_cutoff),  # noqa: B008
    db: Session = Depends(get_db),  # noqa: B008
) -> Response:
    if limit not in _LB_VALID_LIMITS:
        limit = 100
    cc = country.strip().upper() if country else None
    if cc is not None and (len(cc) != _CC_LEN or not cc.isalpha()):
        cc = None
    rating_col, pos_col = _LB_MODE_FIELDS[mode]
    era_filter = (
        RatingSnapshot.captured_at >= cutoff
        if era == "current"
        else RatingSnapshot.captured_at < cutoff
    )
    latest_snap_sq = (
        db.query(func.max(RatingSnapshot.captured_at))
        .filter(RatingSnapshot.account_id == Account.id, era_filter)
        .correlate(Account)
        .scalar_subquery()
    )
    q = (
        db.query(Account, RatingSnapshot)
        .join(
            RatingSnapshot,
            (RatingSnapshot.account_id == Account.id)
            & (RatingSnapshot.captured_at == latest_snap_sq),
        )
        .filter(
            Account.tracked == True,  # noqa: E712
            Account.last_polled_at.isnot(None),
            rating_col.isnot(None),
        )
    )
    if cc is not None:
        q = q.filter(func.upper(Account.country_code) == cc)
    rows = q.order_by(rating_col.desc()).limit(limit).all()

    countries_q = (
        db.query(
            func.upper(Account.country_code).label("cc"),
            func.count(Account.id).filter(rating_col.isnot(None)).label("active"),
            func.count(Account.id).label("tracked"),
        )
        .join(
            RatingSnapshot,
            (RatingSnapshot.account_id == Account.id)
            & (RatingSnapshot.captured_at == latest_snap_sq),
        )
        .filter(
            Account.tracked == True,  # noqa: E712
            Account.last_polled_at.isnot(None),
            Account.country_code.isnot(None),
        )
        .group_by(func.upper(Account.country_code))
        .order_by(func.count(Account.id).desc())
        .all()
    )
    countries = [
        {"code": r.cc, "count": r.active, "tracked": r.tracked}
        for r in countries_q
        if r.cc
    ]

    last_updated: datetime | None = (
        db.query(func.max(RatingSnapshot.captured_at)).filter(era_filter).scalar()
    )
    return templates.TemplateResponse(
        request,
        "leaderboard.html",
        {
            "rows": rows,
            "mode": mode,
            "limit": limit,
            "country": cc,
            "countries": countries,
            "last_updated": last_updated,
            "era": era,
        },
    )


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


# Error handling
@router.get("/health", response_model=HealthResponse, responses={503: {"description": "Service degraded"}})
async def health(db: Session = Depends(get_db)) -> HealthResponse:  # noqa: B008
    try:
        db.execute(text("SELECT 1"))
        db_status: str = "ok"
    except Exception:
        db_status = "error"
    overall = "ok" if db_status == "ok" else "degraded"
    if overall == "degraded":
        raise HTTPException(status_code=503, detail="Service degraded")
    return HealthResponse(status=overall, db=db_status)  # type: ignore[arg-type]


_LANDING_PROFILES = 6


@router.get("/")
async def landing(
    request: Request, db: Session = Depends(get_db)  # noqa: B008
) -> Response:
    # Pick the accounts first: the latest snapshot of every account takes seconds to find.
    # A few spare ones stand in for accounts that were polled but have no snapshot.
    popular = (
        db.query(Account)
        .filter(Account.last_polled_at.isnot(None))
        .order_by(Account.lookup_count.desc())
        .limit(4 * _LANDING_PROFILES)
        .subquery()
    )
    account = aliased(Account, popular)
    latest = aliased(
        RatingSnapshot,
        select(RatingSnapshot)
        .where(RatingSnapshot.account_id == popular.c.id)
        .order_by(RatingSnapshot.captured_at.desc())
        .limit(1)
        .lateral(),
    )
    top_profiles = (
        db.query(account, latest)
        .join(latest, true())
        .order_by(account.lookup_count.desc())
        .limit(_LANDING_PROFILES)
        .all()
    )
    return templates.TemplateResponse(
        request, "landing.html", {"top_profiles": top_profiles}
    )


@router.post("/lookup")
async def lookup(
    request: Request,
    profile: str = Form(...),
    db: Session = Depends(get_db),  # noqa: B008
    client: GeoClient = Depends(get_geo_client),  # noqa: B008
) -> Response:
    try:
        user_id, nick = await resolve_profile(profile, db, client)
    except LookupError as exc:
        return templates.TemplateResponse(
            request,
            "landing.html",
            {"error": str(exc), "top_profiles": []},
            status_code=400,
        )

    account = db.get(Account, user_id)
    if account is None:
        now = datetime.now(tz=UTC)
        account = Account(id=user_id, nick=nick or user_id, tracked=True, created_at=now)
        db.add(account)
    else:
        if not account.tracked:
            account.tracked = True
        if nick is not None and account.nick != nick:
            account.nick = nick
            account.slug = None
    if account.slug is None:
        _assign_slug(db, account)
    account.lookup_count += 1
    db.commit()

    return RedirectResponse(url=f"/profile/{_url_quote(str(account.slug or user_id), safe='')}", status_code=303)


@router.get("/profile/{profile_ref}")
async def profile_page(
    profile_ref: str,
    request: Request,
    forecast: int = Query(default=30, ge=1, le=365),
    era: Literal["current", "legacy"] = Query(default="current"),
    cutoff: datetime = Depends(get_rating_cutoff),  # noqa: B008
    db: Session = Depends(get_db),  # noqa: B008
) -> Response:
    if len(profile_ref) > 100:
        raise HTTPException(status_code=404)

    account = db.get(Account, profile_ref)
    if account is None:
        account = (
            db.query(Account).filter(Account.slug == profile_ref.lower()).first()
        )
    if account is None:
        raise HTTPException(status_code=404)

    account.lookup_count += 1
    db.commit()

    if account.last_polled_at is None:
        return templates.TemplateResponse(
            request,
            "profile.html",
            {"account": account, "collecting": True, "era_empty": False, "era": era},
        )

    snaps: list[RatingSnapshot] = (
        db.query(RatingSnapshot)
        .filter(RatingSnapshot.account_id == account.id)
        .order_by(RatingSnapshot.captured_at.asc())
        .all()
    )
    era_snaps = (
        [s for s in snaps if s.captured_at >= cutoff]
        if era == "current"
        else [s for s in snaps if s.captured_at < cutoff]
    )

    if not era_snaps:
        return templates.TemplateResponse(
            request,
            "profile.html",
            {"account": account, "collecting": False, "era_empty": True, "era": era},
        )

    total_tracked: int = (
        db.query(func.count(func.distinct(RatingSnapshot.account_id)))
        .filter(
            RatingSnapshot.captured_at >= cutoff
            if era == "current"
            else RatingSnapshot.captured_at < cutoff
        )
        .scalar()
        or 0
    )

    summary = summarize_profile(account, era_snaps, total_tracked=total_tracked)

    def _latest_rating(account_id: str | None) -> int | None:
        if not account_id:
            return None
        return (
            db.query(RatingSnapshot.rating)
            .filter(RatingSnapshot.account_id == account_id, RatingSnapshot.rating.isnot(None))
            .order_by(RatingSnapshot.captured_at.desc())
            .limit(1)
            .scalar()
        )

    if era == "current":
        pm = db.get(PlayerMatch, account.id)
        anomaly_row = db.get(AccountAnomaly, account.id)
        anomaly = _anomaly_view(anomaly_row)
        doppel: dict[str, Account | int | None] = {
            "global": db.get(Account, pm.global_match_id) if pm and pm.global_match_id else None,
            "global_sim": pm.global_similarity if pm else None,
            "global_rating": _latest_rating(pm.global_match_id if pm else None),
            "country": db.get(Account, pm.country_match_id) if pm and pm.country_match_id else None,
            "country_sim": pm.country_similarity if pm else None,
            "country_rating": _latest_rating(pm.country_match_id if pm else None),
        }
        legacy = [s for s in snaps if s.captured_at < cutoff]
        fc_7d = forecast_rating(era_snaps, "overall", 7, legacy)
        fc_30d = forecast_rating(era_snaps, "overall", 30, legacy)
        fc_custom: ForecastResult | None = (
            forecast_rating(era_snaps, "overall", forecast, legacy)
            if forecast not in (7, 30)
            else None
        )
    else:
        anomaly = None
        doppel = {
            "global": None, "global_sim": None, "global_rating": None,
            "country": None, "country_sim": None, "country_rating": None,
        }
        fc_7d = fc_30d = fc_custom = None

    return templates.TemplateResponse(
        request,
        "profile.html",
        {
            "summary": summary,
            "collecting": False,
            "era_empty": False,
            "era": era,
            "fc_7d": fc_7d,
            "fc_30d": fc_30d,
            "fc_custom": fc_custom,
            "forecast_horizon": forecast,
            "doppel": doppel,
            "anomaly": anomaly,
        },
    )


# Data validation
@router.get("/api/search", response_model=list[SearchResultItem])
async def search_accounts(
    q: str = Query(default="", min_length=0, max_length=64, description="Search query (min 2 chars to return results)"),
    mode: Literal["overall", "moving", "nomove", "nmpz"] = Query(default="overall", description="Game mode for sorting"),
    country: str | None = Query(default=None, min_length=2, max_length=2, description="Filter by ISO country code"),
    era: Literal["current", "legacy"] = Query(default="current", description="Rating system era"),
    cutoff: datetime = Depends(get_rating_cutoff),  # noqa: B008
    db: Session = Depends(get_db),  # noqa: B008
) -> list[dict[str, object]]:
    if len(q) < 2:
        return []
    cc = country.strip().upper() if country else None
    if cc is not None and (len(cc) != _CC_LEN or not cc.isalpha()):
        cc = None
    rating_col, _ = _LB_MODE_FIELDS[mode]
    era_filter = (
        RatingSnapshot.captured_at >= cutoff
        if era == "current"
        else RatingSnapshot.captured_at < cutoff
    )
    latest_snap_sq = (
        db.query(func.max(RatingSnapshot.captured_at))
        .filter(RatingSnapshot.account_id == Account.id, era_filter)
        .correlate(Account)
        .scalar_subquery()
    )
    base = (
        db.query(Account, RatingSnapshot)
        .outerjoin(
            RatingSnapshot,
            (RatingSnapshot.account_id == Account.id)
            & (RatingSnapshot.captured_at == latest_snap_sq),
        )
        .filter(
            Account.nick.ilike(f"%{q}%"),
            Account.last_polled_at.isnot(None),
        )
    )
    if cc is not None:
        base = base.filter(func.upper(Account.country_code) == cc)
    rows = (
        base.order_by(rating_col.desc().nullslast(), Account.lookup_count.desc())
        .limit(8)
        .all()
    )
    return [
        {
            "id": row.Account.id,
            "nick": row.Account.nick,
            "slug": row.Account.slug,
            "country_code": row.Account.country_code,
            "rating": row.RatingSnapshot.rating if row.RatingSnapshot else None,
            "rating_moving": row.RatingSnapshot.rating_moving if row.RatingSnapshot else None,
            "rating_nomove": row.RatingSnapshot.rating_nomove if row.RatingSnapshot else None,
            "rating_nmpz": row.RatingSnapshot.rating_nmpz if row.RatingSnapshot else None,
            "position_overall": row.RatingSnapshot.position_overall if row.RatingSnapshot else None,
            "position_moving": row.RatingSnapshot.position_moving if row.RatingSnapshot else None,
            "position_nomove": row.RatingSnapshot.position_nomove if row.RatingSnapshot else None,
            "position_nmpz": row.RatingSnapshot.position_nmpz if row.RatingSnapshot else None,
        }
        for row in rows
    ]


@router.get("/api/profile/{user_id}/series", response_model=SeriesResponse)
async def series_api(
    user_id: str,
    db: Session = Depends(get_db),  # noqa: B008
    mode: Literal["overall", "moving", "nomove", "nmpz"] = Query(default="overall", description="Game mode"),
    range_: Literal["7d", "30d", "90d", "all"] = Query(default="30d", alias="range", description="Time range"),
    era: Literal["current", "legacy"] = Query(default="current", description="Rating system era"),
    cutoff: datetime = Depends(get_rating_cutoff),  # noqa: B008
) -> SeriesResponse:
    account = db.get(Account, user_id)
    if account is None:
        raise HTTPException(status_code=404, detail="not found")

    snaps: list[RatingSnapshot] = (
        db.query(RatingSnapshot)
        .filter(RatingSnapshot.account_id == user_id)
        .order_by(RatingSnapshot.captured_at.asc())
        .all()
    )
    era_snaps = (
        [s for s in snaps if s.captured_at >= cutoff]
        if era == "current"
        else [s for s in snaps if s.captured_at < cutoff]
    )
    raw_points = get_series(era_snaps, mode, range_)
    return SeriesResponse(mode=mode, range=range_, points=raw_points)


@router.get("/api/profile/{user_id}/forecast", response_model=ForecastResponse)
async def forecast_api(
    user_id: str,
    db: Session = Depends(get_db),  # noqa: B008
    mode: Literal["overall", "moving", "nomove", "nmpz"] = Query(default="overall", description="Game mode"),
    horizon: int = Query(default=30, ge=1, le=365, description="Forecast horizon in days"),
    era: Literal["current", "legacy"] = Query(default="current", description="Rating system era"),
    cutoff: datetime = Depends(get_rating_cutoff),  # noqa: B008
) -> ForecastResponse:
    account = db.get(Account, user_id)
    if account is None:
        raise HTTPException(status_code=404, detail="not found")

    snaps: list[RatingSnapshot] = (
        db.query(RatingSnapshot)
        .filter(RatingSnapshot.account_id == user_id)
        .order_by(RatingSnapshot.captured_at.asc())
        .all()
    )
    era_snaps = (
        [s for s in snaps if s.captured_at >= cutoff]
        if era == "current"
        else [s for s in snaps if s.captured_at < cutoff]
    )
    legacy = [s for s in snaps if s.captured_at < cutoff] if era == "current" else []
    result = forecast_rating(era_snaps, mode, horizon, legacy)
    return ForecastResponse(
        horizon=result.horizon_days,
        mode=mode,
        predicted_delta=result.predicted_delta,
        predicted_rating=result.predicted_rating,
        confidence=result.confidence,
        n_points=result.n_points,
    )
