import React, { useState, useEffect, useRef } from "react";
import { Navbar } from "./components/Navbar";
import { DashboardPage } from "./pages/DashboardPage";
import { fetchHealth } from "./api/client";

export default function App() {
  const [systemStatus, setSystemStatus] = useState(null);
  const openCreateJobRef = useRef(null);
  const openIngestRef = useRef(null);

  useEffect(() => {
    fetchHealth()
      .then((data) => setSystemStatus(data))
      .catch((err) => console.warn("Backend not reachable yet", err));
  }, []);

  return (
    <div className="min-h-screen bg-[#F7F7F7] text-slate-800 flex flex-col font-sans">
      <Navbar
        systemStatus={systemStatus}
        onOpenCreateJob={() => openCreateJobRef.current?.()}
        onOpenIngest={() => openIngestRef.current?.()}
      />
      <main className="flex-1">
        <DashboardPage
          registerOpenCreateJob={(fn) => {
            openCreateJobRef.current = fn;
          }}
          registerOpenIngest={(fn) => {
            openIngestRef.current = fn;
          }}
        />
      </main>
      <footer className="border-t border-slate-200 bg-white/80 py-4 px-6 text-center text-xs text-slate-500">
        Multimodal Resume Intelligence &amp; Screening Studio • Advisory Scoring Only • Algorithmic Fairness Compliant
      </footer>
    </div>
  );
}
