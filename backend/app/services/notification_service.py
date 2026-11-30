import logging
from datetime import datetime, timezone

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.session import SessionLocal
from app.models.models import Notification

log = logging.getLogger(__name__)


def create_notification(
    db: Session,
    *,
    user_id: int,
    event_type: str,
    title: str,
    message: str,
    severity: str = "info",
    case_id: int | None = None,
    image_id: int | None = None,
    analysis_id: int | None = None,
    xai_explanation_id: int | None = None,
    dedupe_key: str | None = None,
) -> Notification | None:
    """Create one notification; duplicate keys are treated as success."""
    row = Notification(
        user_id=user_id,
        event_type=event_type,
        title=title,
        message=message,
        severity=severity,
        case_id=case_id,
        image_id=image_id,
        analysis_id=analysis_id,
        xai_explanation_id=xai_explanation_id,
        dedupe_key=dedupe_key,
    )
    try:
        db.add(row)
        db.commit()
        db.refresh(row)
        return row
    except IntegrityError:
        db.rollback()
        if dedupe_key is None:
            return None
        return db.query(Notification).filter_by(user_id=user_id, dedupe_key=dedupe_key).first()
    except Exception:
        db.rollback()
        log.exception("Notification creation failed for user %s", user_id)
        return None


def safe_create_notification(**kwargs) -> Notification | None:
    """Persist a notification in an isolated transaction.

    Notifications are secondary effects: an unavailable notification table or
    a failed insert must not roll back the already-completed operation.
    """
    with SessionLocal() as db:
        return create_notification(db, **kwargs)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
