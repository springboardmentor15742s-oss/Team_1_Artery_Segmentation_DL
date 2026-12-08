import { Link } from "react-router-dom";
import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { Notification } from "../api/types";
import Icon from "../components/Icon";
import { formatLocalDateTime } from "../utils/datetime";

export default function Notifications() {
  const [items, setItems] = useState<Notification[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const load = () => { setLoading(true); void api.listNotifications().then((data) => setItems(data.items)).catch((err: Error) => setError(err.message)).finally(() => setLoading(false)); };
  useEffect(load, []);
  const markRead = async (item: Notification) => { if (!item.is_read) { const updated = await api.markNotificationRead(item.id); setItems((current) => current.map((row) => row.id === updated.id ? updated : row)); } };
  const markAll = async () => { await api.markAllNotificationsRead(); setItems((current) => current.map((item) => ({ ...item, is_read: true, read_at: new Date().toISOString() }))); };
  return (
    <div className="page-shell notifications-page">
      <header className="page-header">
        <div>
          <p className="eyebrow">Workspace updates</p>
          <h1>Notifications</h1>
          <p className="page-description">System and analysis alerts for the current account.</p>
        </div>
      </header>

      <div className="toolbar notifications-toolbar"><button className="btn btn-secondary" type="button" onClick={() => void markAll()} disabled={!items.some((item) => !item.is_read)}><Icon name="check" /> Mark all as read</button><button className="btn btn-secondary" type="button" onClick={load}><Icon name="clock" /> Refresh</button></div>
      {loading && <section className="panel notification-empty">Loading notifications…</section>}
      {error && <section className="panel panel-error">{error}</section>}
      {!loading && !error && items.length === 0 && <section className="panel notification-empty"><Icon name="notifications" /><strong>No notifications</strong><p>Analysis, upload, XAI, and report events for this account will appear here.</p><Link to="/cases" className="text-link">Browse cases <Icon name="arrow" /></Link></section>}
      {!loading && items.length > 0 && <section className="notification-list">{items.map((item) => <article key={item.id} className={`panel notification-item ${item.is_read ? "read" : "unread"}`} onClick={() => void markRead(item)}><div><strong>{item.title}</strong><p>{item.message}</p><small>{formatLocalDateTime(item.created_at) ?? "Timestamp unavailable"}</small></div>{item.case_id && <Link to={`/cases/${item.case_id}`} onClick={(event) => event.stopPropagation()}>Open case</Link>}</article>)}</section>}
    </div>
  );
}
