import json

import pytest
from PIL import Image

from app.db.session import SessionLocal
from app.models.models import Notification, User
from app.services import dataset_service


def _write_dataset(root, *, task_dir="syntax", invalid=False):
    split_root = root / task_dir / "train"
    (split_root / "images").mkdir(parents=True)
    (split_root / "annotations").mkdir(parents=True)
    Image.new("RGB", (8, 6), "black").save(split_root / "images" / "1.png")
    payload = {
        "images": [{"id": 11, "file_name": "1.png", "width": 8, "height": 6}],
        "annotations": [{"id": 7, "image_id": 11, "category_id": 1, "segmentation": [[1, 1, 6, 1, 6, 4, 1, 4]]}],
        "categories": [{"id": 1, "name": "vessel"}],
    }
    (split_root / "annotations" / "train.json").write_text("{bad" if invalid else json.dumps(payload), encoding="utf-8")
    for split in ("val", "test"):
        (root / task_dir / split / "images").mkdir(parents=True)
        (root / task_dir / split / "annotations").mkdir(parents=True)
        (root / task_dir / split / "annotations" / f"{split}.json").write_text(json.dumps({"images": [], "annotations": [], "categories": []}), encoding="utf-8")


def test_dataset_service_pairs_by_filename_and_renders_polygon(tmp_path, monkeypatch):
    _write_dataset(tmp_path)
    monkeypatch.setattr(dataset_service.settings, "ARCADE_DATA_ROOT", str(tmp_path))
    result = dataset_service.samples("arcade_syntax", split="train", page=1, page_size=10)
    assert result["total"] == 1
    assert result["items"][0]["file_name"] == "1.png"
    assert result["items"][0]["annotation_count"] == 1
    assert dataset_service.annotation_preview("arcade_syntax", "train::1.png").startswith(b"\x89PNG")


def test_dataset_service_rejects_invalid_json_and_path_traversal(tmp_path, monkeypatch):
    _write_dataset(tmp_path, invalid=True)
    monkeypatch.setattr(dataset_service.settings, "ARCADE_DATA_ROOT", str(tmp_path))
    with pytest.raises(dataset_service.DatasetError):
        dataset_service.samples("arcade_syntax", split="train")
    with pytest.raises(dataset_service.DatasetError):
        dataset_service.sample_detail("arcade_syntax", "train::../secret.png")


def test_arcade_inventory_is_exposed(client, researcher, tmp_path, monkeypatch):
    _write_dataset(tmp_path)
    _write_dataset(tmp_path, task_dir="stenosis")
    monkeypatch.setattr(dataset_service.settings, "ARCADE_DATA_ROOT", str(tmp_path))

    response = client.get("/api/datasets", headers=researcher)
    assert response.status_code == 200, response.text
    items = {item["dataset_id"]: item for item in response.json()["items"]}
    assert items["arcade_syntax"]["image_count"] == 1
    assert items["arcade_stenosis"]["image_count"] == 1


def test_notifications_are_account_scoped_and_read_idempotently(client, researcher):
    with SessionLocal() as db:
        user = db.query(User).filter_by(email="res@example.com").one()
        db.add(Notification(user_id=user.id, event_type="test", title="Test", message="Hello"))
        db.commit()
    listing = client.get("/api/notifications", headers=researcher)
    assert listing.status_code == 200
    notification_id = listing.json()["items"][0]["id"]
    assert listing.json()["unread_count"] == 1
    assert client.patch(f"/api/notifications/{notification_id}/read", headers=researcher).status_code == 200
    assert client.patch(f"/api/notifications/{notification_id}/read", headers=researcher).status_code == 200
    assert client.get("/api/notifications/unread-count", headers=researcher).json() == {"unread_count": 0}


def test_notification_duplicate_key_is_retry_safe(client, researcher):
    with SessionLocal() as db:
        user = db.query(User).filter_by(email="res@example.com").one()
        first = Notification(user_id=user.id, event_type="test", title="Test", message="Hello", dedupe_key="same")
        db.add(first)
        db.commit()
        duplicate = Notification(user_id=user.id, event_type="test", title="Test", message="Hello", dedupe_key="same")
        db.add(duplicate)
        with pytest.raises(Exception):
            db.commit()
        db.rollback()
        assert db.query(Notification).filter_by(user_id=user.id, dedupe_key="same").count() == 1
