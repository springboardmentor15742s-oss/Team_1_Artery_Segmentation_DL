"""add persisted X-ray explanations

Revision ID: 0003
Revises: 0002
"""
from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0003"
down_revision: str | Sequence[str] | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "xray_explanations",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("case_id", sa.Integer(), nullable=False),
        sa.Column("image_id", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("method", sa.String(length=64), nullable=False),
        sa.Column("model_name", sa.String(length=128), nullable=False),
        sa.Column("model_architecture", sa.String(length=128), nullable=False),
        sa.Column("target_layer", sa.String(length=128), nullable=False),
        sa.Column("target_type", sa.String(length=128), nullable=False),
        sa.Column("target_description", sa.Text(), nullable=False),
        sa.Column("normalization", sa.String(length=128), nullable=False),
        sa.Column("original_dimensions", sa.JSON(), nullable=False),
        sa.Column("model_input_shape", sa.JSON(), nullable=False),
        sa.Column("explanation_duration_ms", sa.Float(), nullable=False),
        sa.Column("heatmap_path", sa.String(length=512), nullable=False),
        sa.Column("overlay_path", sa.String(length=512), nullable=False),
        sa.Column("centerline_overlay_path", sa.String(length=512), nullable=True),
        sa.Column("candidate_heatmap_path", sa.String(length=512), nullable=True),
        sa.Column("candidate_localization_path", sa.String(length=512), nullable=True),
        sa.Column("geometry_status", sa.String(length=32), nullable=False),
        sa.Column("geometry_error", sa.Text(), nullable=True),
        sa.Column("geometry_metadata", sa.JSON(), nullable=True),
        sa.Column("disclaimer", sa.Text(), nullable=False),
        sa.Column("source_sha256", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_by", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(["case_id"], ["cases.id"]),
        sa.ForeignKeyConstraint(["image_id"], ["images.id"]),
        sa.ForeignKeyConstraint(["created_by"], ["users.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("case_id", "image_id", name="uq_xray_explanation_case_image"),
    )
    op.create_index(op.f("ix_xray_explanations_case_id"), "xray_explanations", ["case_id"], unique=False)
    op.create_index(op.f("ix_xray_explanations_image_id"), "xray_explanations", ["image_id"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_xray_explanations_image_id"), table_name="xray_explanations")
    op.drop_index(op.f("ix_xray_explanations_case_id"), table_name="xray_explanations")
    op.drop_table("xray_explanations")
