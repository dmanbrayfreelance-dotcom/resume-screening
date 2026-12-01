import axios from "axios";

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ||
  (import.meta.env.DEV ? "/api" : "https://resume-screening-tvrt.onrender.com/api")
).replace(/\/$/, "");

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  headers: import.meta.env.VITE_ADMIN_API_KEY
    ? { "X-API-Key": import.meta.env.VITE_ADMIN_API_KEY }
    : undefined,
});

export const fetchHealth = async () => {
  const res = await apiClient.get("/health");
  return res.data;
};

export const fetchJobs = async () => {
  const res = await apiClient.get("/jobs/");
  return res.data;
};

export const fetchJob = async (jobId) => {
  const res = await apiClient.get(`/jobs/${jobId}`);
  return res.data;
};

export const createJob = async (jobData) => {
  const res = await apiClient.post("/jobs/", jobData);
  return res.data;
};

export const updateJobWeights = async (jobId, weights) => {
  const res = await apiClient.patch(`/jobs/${jobId}/weights`, weights);
  return res.data;
};

export const evaluateCandidate = async (formData) => {
  const res = await apiClient.post("/candidates/evaluate", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return res.data;
};

export const rerankCandidates = async (jobId) => {
  const res = await apiClient.post(`/candidates/re-rank/${jobId}`);
  return res.data;
};

export const fetchCandidates = async (jobId) => {
  const params = jobId ? { job_id: jobId } : {};
  const res = await apiClient.get("/candidates/", { params });
  return res.data;
};

export const fetchCandidate = async (candidateId) => {
  const res = await apiClient.get(`/candidates/${candidateId}`);
  return res.data;
};

export const deleteCandidate = async (candidateId) => {
  await apiClient.delete(`/candidates/${candidateId}`);
};

export const fetchLeaderboard = async (jobId, mode = "hybrid") => {
  const res = await apiClient.get(`/analytics/leaderboard/${jobId}`, {
    params: { mode },
  });
  return res.data;
};

export const fetchFairnessAudit = async (jobId, mode = "hybrid") => {
  const res = await apiClient.get(`/analytics/fairness/${jobId}`, {
    params: { mode },
  });
  return res.data;
};

export const downloadExport = async (jobId, format, mode = "hybrid") => {
  const res = await apiClient.get(`/analytics/export/${jobId}`, {
    params: { format, mode },
    responseType: "blob",
  });
  const url = window.URL.createObjectURL(new Blob([res.data]));
  const link = document.createElement("a");
  link.href = url;
  link.setAttribute("download", `screening_export_${jobId}_${mode}.${format}`);
  document.body.appendChild(link);
  link.click();
  link.parentNode?.removeChild(link);
};

export const fetchExperimentResults = async () => {
  const res = await apiClient.get("/analytics/results");
  return res.data;
};
