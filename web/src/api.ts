export type Lang = "en" | "ar";
export type Bi = { value: string; en: string; ar: string };

export interface Profile {
  name: string;
  cv_text: string;
  level: string;
  target_role: string | null;
  locations: string[];
  evidence: Record<string, { score: number; n: number }>;
  liked: string[];
  self_rated: Record<string, number>;
  done_courses: string[];
  language: Lang;
  weekly_hours: number;
}

export interface Meta {
  roles: (Bi & { family: string })[];
  levels: Bi[];
  kinds: Bi[];
  difficulties: Bi[];
  topics: (Bi & { tech: boolean })[];
  criteria: (Bi & { weight: number })[];
  families: Record<string, { en: string; ar: string }>;
  parts: Record<string, { en: string; ar: string }>;
  bands: string[];
  sample_cv: string;
  catalog: { jobs: number; courses: number; synthetic: boolean };
  engine: { provider: string; embedder: string };
}

export interface Job {
  id: string;
  title: string;
  company: string;
  location: string;
  level: string;
  role: string;
  family: string;
  description: string;
  skills: string[];
  requirements: Record<string, number>;
  rank: number;
  score: number;
  parts: Record<string, number>;
  matched: string[];
  missing: string[];
  reasons: string[];
  level_fit: "ok" | "up" | "down";
  have: Record<string, number>;
  evidence: Record<string, { score: number; n: number }>;
  focus: string[];
}

export interface Gap {
  topic: string;
  label: string;
  weight: number;
  jobs: number;
  unlocks: number;
  have: number;
  coverage_before: number;
  coverage_after: number;
  new_jobs: { id: string; title: string }[];
}

export interface JobsResponse {
  jobs: Job[];
  gaps: Gap[];
  next_skills: { skill: string; confidence: number }[];
  is_cold: boolean;
  constraint_matches: number | null;
  catalog_size: number;
}

export interface Course {
  id: string;
  title: string;
  provider: string;
  url: string;
  topics: string[];
  level: string;
  band: string;
  language: string;
  format: string;
  free: boolean;
  est_hours: number;
  verified: boolean;
}

export type Reason =
  | { kind: "need"; topic: string; label: string; importance: number }
  | { kind: "level"; topic: string; you: string; course: string; fit: "match" | "stretch" | "open" | "review" | "far" }
  | { kind: "time"; hours: number; weeks: number; weekly_hours: number }
  | { kind: "also"; topics: string[]; labels: string[] }
  | { kind: "language"; language: string };

export interface CourseRec {
  id: string;
  course: Course;
  score: number;
  rank: number;
  topics: string[];
  target_topic: string;
  level_fit: number;
  need: number;
  reasons: Reason[];
}

export interface TopicLevel {
  topic: string;
  label: string;
  proficiency: number;
  band: number;
  band_name: string;
  source: "interview" | "interview+self" | "self" | "self+cv" | "cv" | "assumed";
}

export interface PathStep {
  band: number;
  band_name: string;
  status: "done" | "now" | "next";
  course: Course | null;
}

export interface CoursesResponse {
  levels: Record<string, TopicLevel>;
  need: Record<string, number>;
  recommendations: CourseRec[];
  paths: Record<string, PathStep[]>;
  focus_topics: string[];
  based_on: { target_role: string | null; jobs: { id: string; title: string }[]; interview_topics: string[]; self_rated: string[] };
}

export interface Evaluation {
  overall: number;
  technical: number;
  relevance: number;
  depth: number;
  problem_solving: number;
  communication: number;
  completeness: number;
  strengths: string[];
  weaknesses: string[];
  strengths_ar?: string[];
  weaknesses_ar?: string[];
  improvement: string;
  improvement_ar?: string;
  missing_concepts: string[];
  covered_concepts: string[];
  matched_terms: string[];
  model_answer: string;
  signals: { words: number; filler_count: number; [k: string]: unknown };
  moe: { overall: number; agreement_mae: number } | null;
}

export interface HistoryItem {
  number: number;
  question: string;
  question_ar: string;
  topic: string;
  kind: string;
  difficulty: string;
  source: string;
  answer: string;
  seconds: number | null;
  evaluation: Evaluation;
  decision: { action: string; difficulty: string; reason: string; reason_ar?: string };
}

export interface Report {
  candidate: string;
  role: string;
  level: string;
  kind: string;
  overall_score: number;
  question_count: number;
  verdict?: { key: string; en: string; ar: string };
  criterion_averages: Record<string, number>;
  topic_scores?: Record<string, number>;
  knowledge_gaps?: string[];
  study_topics?: string[];
  summary: string;
  summary_ar: string;
  recommendations: string[];
  recommendations_ar: string[];
  difficulty_path?: string[];
  avg_seconds?: number | null;
  expert_panel?: { confidence: number | null; agreement_gap: number | null };
  per_question?: (Evaluation & { number: number; question: string; answer: string; topic: string; difficulty: string; question_ar: string })[];
  notice?: string | null;
}

export interface InterviewState {
  id: string;
  db_id: number;
  status: "active" | "completed";
  number: number;
  total: number;
  difficulty: string;
  adaptive: boolean;
  config: { candidate: string; role: string; level: string; kind: string; difficulty_mode: string; total: number; focus_topics?: string[] };
  notice: string | null;
  job_id: string | null;
  question: { text: string; topic: string; kind: string; source: string; text_ar: string; fallback: boolean } | null;
  history: HistoryItem[];
  report: Report | null;
}

export interface ApplyResponse {
  evidence: Profile["evidence"];
  topic_changes: Record<string, { before: number; after: number; label: string }>;
  chosen: { id: string; title: string; fit_before: number; fit_after: number } | null;
  movements: { id: string; title: string; before: number | null; after: number | null }[];
}

export interface Dashboard {
  count: number;
  average: number | null;
  best: number | null;
  trend: { id: number; score: number; role: string; at: string }[];
  criteria: Record<string, number>;
  topics: { topic: string; label: string; score: number; n: number }[];
  sessions: { id: number; role: string; level: string; kind: string; overall_score: number; created_at: string; verdict: { key?: string; en?: string; ar?: string }; questions: number }[];
}

export const SERVER_DOWN = "__server_down__";

export class ApiError extends Error {}

async function call<T>(path: string, body?: unknown, method?: string): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, {
      method: method ?? (body === undefined ? "GET" : "POST"),
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError(SERVER_DOWN);
  }
  if (!res.ok) {
    let detail: string | null = null;
    try {
      const j = await res.json();
      if (typeof j.detail === "string") detail = j.detail;
    } catch {
      detail = null;
    }
    if (detail === null && res.status >= 500) throw new ApiError(SERVER_DOWN);
    throw new ApiError(detail ?? `${res.status} ${res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  meta: () => call<Meta>("/meta"),
  jobs: (profile: Profile, exclude: string[], diversity: number) => call<JobsResponse>("/jobs/recommend", { profile, exclude, diversity, k: 10 }),
  courses: (profile: Profile, focus?: string | null) => call<CoursesResponse>("/courses/recommend", { profile, k: 8, focus: focus ?? null }),
  courseFeedback: (profile: Profile, course_id: string, verdict: "too_easy" | "just_right" | "too_hard") =>
    call<{ self_rated: Record<string, number>; changed: { topic: string; label: string; before: string; after: string }[] }>("/courses/feedback", { profile, course_id, verdict }),
  startInterview: (cfg: Record<string, unknown>) => call<InterviewState>("/interview/start", cfg),
  getInterview: (id: string) => call<InterviewState>(`/interview/${id}`),
  answer: (id: string, answer: string, seconds: number) => call<{ item: HistoryItem; state: InterviewState }>(`/interview/${id}/answer`, { answer, seconds }),
  finish: (id: string) => call<InterviewState>(`/interview/${id}/finish`, {}),
  demo: (id: string, quality: "strong" | "partial" | "weak") => call<{ answer: string }>(`/interview/${id}/demo/${quality}`),
  apply: (profile: Profile, session_id: number, job_id: string | null) => call<ApplyResponse>("/career/apply", { profile, session_id, job_id }),
  dashboard: () => call<Dashboard>("/dashboard"),
  report: (dbId: number) => call<Report>(`/sessions/${dbId}/report`),
};
