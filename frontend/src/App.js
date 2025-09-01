import React, { useEffect, useMemo, useRef, useState } from "react";
import "./App.css";
import axios from "axios";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "./components/ui/tabs.jsx";
import { Card, CardContent, CardHeader, CardTitle } from "./components/ui/card.jsx";
import { Button } from "./components/ui/button.jsx";
import { Input } from "./components/ui/input.jsx";
import { Textarea } from "./components/ui/textarea.jsx";
import { Toaster as Sonner } from "./components/ui/sonner.jsx";
import { Plus, Play, BotMessageSquare, Loader2, CheckCircle2, AlertCircle } from "lucide-react";

const BACKEND_URL = (process.env.REACT_APP_BACKEND_URL || (import.meta && import.meta.env && import.meta.env.REACT_APP_BACKEND_URL)) || "";
const API = `${BACKEND_URL}/api`;

const initialNodes = [];

function useInterval(callback, delay) {
  const savedCallback = useRef();
  useEffect(() => {
    savedCallback.current = callback;
  }, [callback]);
  useEffect(() => {
    if (delay === null) return;
    const id = setInterval(() => savedCallback.current && savedCallback.current(), delay);
    return () => clearInterval(id);
  }, [delay]);
}

function PipelineCanvas({ onRun, project, setProject, validating, setValidating }) {
  const [nodes, setNodes] = useState(initialNodes);
  const [edges, setEdges] = useState([]);
  const [name, setName] = useState(project?.name || "My First LLM Project");
  const [hints, setHints] = useState([]);
  const [isValid, setIsValid] = useState(false);

  const addNode = (type) => {
    const id = crypto.randomUUID();
    const defaults = {
      data: { name: "Sample Dataset", size: "1.2 MB" },
      base_model: { name: "gpt-neo-mini", params: { lr: 2e-5 } },
      fine_tune: { epochs: 5, lr: 1e-4 },
      eval: { metric: "accuracy" },
      deploy: { visibility: "private" },
    };
    const node = { id, type, params: defaults[type] || {} };
    setNodes((prev) => [...prev, node]);
    if (nodes.length) {
      const last = nodes[nodes.length - 1];
      setEdges((prev) => [...prev, { source: last.id, target: id }]);
    }
  };

  const validate = async () => {
    try {
      setValidating(true);
      const res = await axios.post(`${API}/pipeline/validate`, { nodes, edges });
      setHints(res.data.hints || []);
      setIsValid(res.data.valid);
      return res.data.valid;
    } catch (e) {
      setHints(["Validation error. Please try again."]);
      setIsValid(false);
      return false;
    } finally {
      setValidating(false);
    }
  };

  const saveProject = async () => {
    const payload = {
      id: project?.id,
      name,
      canvas: { nodes, edges, base_model: nodes.find(n => n.type === "base_model")?.params || {} },
    };
    const res = await axios.post(`${API}/projects`, payload);
    setProject(res.data);
    return res.data;
  };

  const runPipeline = async () => {
    const ok = await validate();
    if (!ok) return;
    const p = await saveProject();
    const res = await axios.post(`${API}/training_jobs/start`, { project_id: p.id });
    onRun(res.data);
  };

  const NodeCard = ({ n, idx }) => (
    <div className="relative">
      <Card className="mb-4 shadow-sm hover:shadow transition-shadow">
        <CardHeader className="pb-3">
          <CardTitle className="text-base flex items-center gap-2">
            <span className="inline-flex items-center justify-center w-6 h-6 rounded-full bg-neutral-100 text-neutral-800 text-xs">{idx + 1}</span>
            {n.type.replace("_", " ").toUpperCase()}
          </CardTitle>
        </CardHeader>
        <CardContent className="pt-0 text-sm text-neutral-600">
          <div className="grid grid-cols-2 gap-3">
            {Object.entries(n.params || {}).map(([k, v]) => (
              <div key={k} className="space-y-1">
                <div className="text-xs text-neutral-500">{k}</div>
                <Input value={String(v)} onChange={(e) => {
                  const val = e.target.value;
                  setNodes((prev) => prev.map(x => x.id === n.id ? { ...x, params: { ...x.params, [k]: val } } : x));
                }} />
              </div>
            ))}
          </div>
        </CardContent>
      </Card>
      {idx &lt; nodes.length - 1 &amp;&amp; (
        <div className="ml-3 h-6 border-l-2 border-dashed border-neutral-300" />
      )}
    </div>
  );

  return (
    <div className="grid grid-cols-12 gap-6">
      <div className="col-span-3 space-y-3">
        <Card>
          <CardHeader>
            <CardTitle>Project</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <Input value={name} onChange={(e) => setName(e.target.value)} />
            <div className="flex flex-wrap gap-2">
              <Button onClick={() => addNode("data")} size="sm"><Plus className="w-4 h-4" /> Data</Button>
              <Button onClick={() => addNode("base_model")} size="sm"><Plus className="w-4 h-4" /> Base Model</Button>
              <Button onClick={() => addNode("fine_tune")} size="sm"><Plus className="w-4 h-4" /> Fine‑Tune</Button>
              <Button onClick={() => addNode("eval")} size="sm"><Plus className="w-4 h-4" /> Eval</Button>
              <Button onClick={() => addNode("deploy")} size="sm"><Plus className="w-4 h-4" /> Deploy</Button>
            </div>
            <div className="flex gap-2 pt-1">
              <Button variant="secondary" onClick={validate} disabled={validating}>{validating ? <Loader2 className="w-4 h-4 animate-spin" /> : "Validate"}</Button>
              <Button onClick={runPipeline}><Play className="w-4 h-4" /> Run</Button>
            </div>
            {hints.length &gt; 0 &amp;&amp; (
              <div className="text-sm text-amber-700 bg-amber-50 border border-amber-200 rounded p-3">
                <div className="font-medium mb-1 flex items-center gap-2"><AlertCircle className="w-4 h-4" /> Fix to run:</div>
                <ul className="list-disc pl-5 space-y-1">
                  {hints.map((h, i) => (<li key={i}>{h}</li>))}
                </ul>
              </div>
            )}
            {isValid &amp;&amp; hints.length === 0 &amp;&amp; (
              <div className="text-sm text-green-700 bg-green-50 border border-green-200 rounded p-2 flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4" /> Graph looks good. You can run!
              </div>
            )}
          </CardContent>
        </Card>
      </div>
      <div className="col-span-9">
        <Card>
          <CardHeader>
            <CardTitle>Pipeline Canvas</CardTitle>
          </CardHeader>
          <CardContent>
            {nodes.length === 0 ? (
              <div className="text-neutral-500">Add nodes to assemble your first pipeline.</div>
            ) : (
              <div>
                {nodes.map((n, idx) => (
                  <NodeCard key={n.id} n={n} idx={idx} />
                ))}
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

function JobsPanel({ onReadyModel }) {
  const [jobs, setJobs] = useState([]);
  const [loading, setLoading] = useState(false);
  const [activeJob, setActiveJob] = useState(null);
  const [logs, setLogs] = useState([]);

  const fetchJob = async (id) => {
    const res = await axios.get(`${API}/training_jobs/${id}`);
    return res.data;
  };
  const fetchLogs = async (id) => {
    const res = await axios.get(`${API}/training_jobs/${id}/logs`);
    setLogs(res.data.logs || []);
  };

  useInterval(async () => {
    const running = jobs.filter(j => j.status === "queued" || j.status === "running");
    if (running.length === 0) return;
    setLoading(true);
    try {
      const updates = await Promise.all(running.map(j => fetchJob(j.id)));
      setJobs(prev => prev.map(j => updates.find(u => u.id === j.id) || j));
      const aj = activeJob ? updates.find(u => u.id === activeJob.id) || activeJob : null;
      if (aj) {
        setActiveJob(aj);
        fetchLogs(aj.id);
        if (aj.status === "completed" &amp;&amp; aj.model_id) {
          onReadyModel(aj.model_id);
        }
      }
    } catch (e) {
      // ignore polling errors
    } finally {
      setLoading(false);
    }
  }, 1000);

  const attachJob = (job) => {
    setJobs(prev => [job, ...prev.filter(j => j.id !== job.id)]);
    setActiveJob(job);
    fetchLogs(job.id);
  };

  // Expose method on window for simple pass from PipelineCanvas
  useEffect(() => {
    window.__attachJob = attachJob;
  }, []);

  return (
    <div className="grid grid-cols-12 gap-6">
      <div className="col-span-5">
        <Card>
          <CardHeader>
            <CardTitle>Training Jobs</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            {jobs.length === 0 ? (
              <div className="text-neutral-500">No jobs yet. Run your pipeline to start training.</div>
            ) : (
              jobs.map(j => (
                <div key={j.id} className="p-3 border rounded hover:bg-neutral-50 cursor-pointer" onClick={() => {setActiveJob(j); fetchLogs(j.id);}}>
                  <div className="flex items-center justify-between">
                    <div className="font-medium">Job {j.id.slice(0, 6)}</div>
                    <div className={`text-xs px-2 py-1 rounded ${j.status === 'completed' ? 'bg-green-100 text-green-700' : j.status === 'running' ? 'bg-blue-100 text-blue-700' : j.status === 'failed' ? 'bg-red-100 text-red-700' : 'bg-amber-100 text-amber-700'}`}>{j.status}</div>
                  </div>
                  <div className="text-xs text-neutral-500">{j.started_at}</div>
                </div>
              ))
            )}
          </CardContent>
        </Card>
      </div>
      <div className="col-span-7">
        <Card>
          <CardHeader>
            <CardTitle>Job Detail</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            {!activeJob ? (
              <div className="text-neutral-500">Select a job to view logs and metrics.</div>
            ) : (
              <>
                <div className="flex items-center gap-3">
                  <div className={`text-xs px-2 py-1 rounded ${activeJob.status === 'completed' ? 'bg-green-100 text-green-700' : activeJob.status === 'running' ? 'bg-blue-100 text-blue-700' : activeJob.status === 'failed' ? 'bg-red-100 text-red-700' : 'bg-amber-100 text-amber-700'}`}>{activeJob.status}</div>
                  {loading &amp;&amp; <Loader2 className="w-4 h-4 animate-spin text-neutral-500" />}
                </div>
                <div className="text-sm">
                  <div>Metrics: {activeJob.metrics ? JSON.stringify(activeJob.metrics) : "{}"}</div>
                </div>
                <div className="h-48 overflow-auto border rounded p-2 bg-neutral-50 text-xs">
                  {logs.map((l, i) => (<div key={i}>{l}</div>))}
                </div>
              </>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

function ModelsPanel({ modelId }) {
  const [currentId, setCurrentId] = useState(modelId);
  const [prompt, setPrompt] = useState("");
  const [answer, setAnswer] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => { if (modelId) setCurrentId(modelId); }, [modelId]);

  const infer = async () => {
    if (!currentId) return;
    setBusy(true);
    setAnswer("");
    try {
      const res = await axios.post(`${API}/models/${currentId}/infer`, { prompt });
      setAnswer(res.data.text || JSON.stringify(res.data));
    } catch (e) {
      setAnswer("Error running inference. Try again.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="grid grid-cols-12 gap-6">
      <div className="col-span-5">
        <Card>
          <CardHeader>
            <CardTitle>Test Console</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <Input placeholder="Model ID" value={currentId || ""} onChange={(e) => setCurrentId(e.target.value)} />
            <Textarea rows={6} placeholder="Ask your model something…" value={prompt} onChange={(e) => setPrompt(e.target.value)} />
            <Button onClick={infer} disabled={!currentId || busy}>{busy ? <Loader2 className="w-4 h-4 animate-spin" /> : "Run"}</Button>
          </CardContent>
        </Card>
      </div>
      <div className="col-span-7">
        <Card>
          <CardHeader>
            <CardTitle>Output</CardTitle>
          </CardHeader>
          <CardContent>
            <pre className="whitespace-pre-wrap text-sm text-neutral-700 bg-neutral-50 border rounded p-3 min-h-[180px]">{answer || "Run inference to see output…"}</pre>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

function AICoach() {
  const [messages, setMessages] = useState([{ role: "assistant", content: "Hi! I’m your AI Coach. Build your first pipeline and I’ll guide you." }]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);

  const send = async () => {
    if (!input.trim()) return;
    const next = [...messages, { role: "user", content: input }];
    setMessages(next);
    setInput("");
    setBusy(true);
    try {
      const res = await axios.post(`${API}/ai/coach`, { messages: next });
      setMessages((prev) => [...prev, { role: res.data.role || "assistant", content: res.data.content }]);
    } catch (e) {
      setMessages((prev) => [...prev, { role: "assistant", content: "I hit a hiccup. Please try again." }]);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="grid grid-cols-12 gap-6">
      <div className="col-span-8">
        <Card>
          <CardHeader>
            <CardTitle>AI Coach</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="h-[360px] overflow-auto space-y-3">
              {messages.map((m, i) => (
                <div key={i} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                  <div className={`${m.role === 'user' ? 'bg-indigo-600 text-white' : 'bg-neutral-100 text-neutral-800'} px-3 py-2 rounded-lg max-w-[80%] text-sm`}>{m.content}</div>
                </div>
              ))}
            </div>
            <div className="mt-3 flex gap-2">
              <Input placeholder="Ask for help…" value={input} onChange={(e) => setInput(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') send(); }} />
              <Button onClick={send} disabled={busy}>{busy ? <Loader2 className="w-4 h-4 animate-spin" /> : <><BotMessageSquare className="w-4 h-4" /> Send</>}</Button>
            </div>
          </CardContent>
        </Card>
      </div>
      <div className="col-span-4">
        <Card>
          <CardHeader>
            <CardTitle>Tips</CardTitle>
          </CardHeader>
          <CardContent className="text-sm text-neutral-600 space-y-2">
            <div>• Start simple: Data → BaseModel → Fine‑Tune</div>
            <div>• 3–5 epochs are enough for your first run</div>
            <div>• Watch loss go down and accuracy go up</div>
            <div>• Test your model right after training</div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

function App() {
  const [activeTab, setActiveTab] = useState("pipeline");
  const [project, setProject] = useState(null);
  const [validating, setValidating] = useState(false);
  const [latestModelId, setLatestModelId] = useState(null);

  const handleRun = (job) => {
    // Attach into Jobs panel via simple bridge
    if (window.__attachJob) window.__attachJob(job);
    setActiveTab("jobs");
  };

  return (
    <div className="min-h-screen bg-[radial-gradient(40%_60%_at_20%_20%,#f0f2f6_0%,transparent_60%),radial-gradient(30%_40%_at_80%_10%,#f8fbff_0%,transparent_60%)]">
      <Sonner position="top-right" />
      <header className="sticky top-0 z-10 backdrop-blur bg-white/70 border-b">
        <div className="max-w-6xl mx-auto px-6 py-3 flex items-center justify-between">
          <div className="font-semibold text-lg tracking-tight">LLM Workshop</div>
          <div className="text-xs text-neutral-500">Backend: {BACKEND_URL ? "connected" : "set REACT_APP_BACKEND_URL"}</div>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-6 py-8 space-y-6">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight">Build &amp; Train your first niche LLM</h1>
            <p className="text-neutral-600">Assemble a minimal pipeline, run a live training simulation, then test your model in the console.</p>
          </div>
        </div>

        <Tabs value={activeTab} onValueChange={setActiveTab}>
          <TabsList>
            <TabsTrigger value="pipeline">Pipeline</TabsTrigger>
            <TabsTrigger value="jobs">Jobs</TabsTrigger>
            <TabsTrigger value="models">Models</TabsTrigger>
            <TabsTrigger value="coach">AI Coach</TabsTrigger>
          </TabsList>

          <TabsContent value="pipeline" className="pt-4">
            <PipelineCanvas onRun={handleRun} project={project} setProject={setProject} validating={validating} setValidating={setValidating} />
          </TabsContent>

          <TabsContent value="jobs" className="pt-4">
            <JobsPanel onReadyModel={(mid) => { setLatestModelId(mid); setActiveTab("models"); }} />
          </TabsContent>

          <TabsContent value="models" className="pt-4">
            <ModelsPanel modelId={latestModelId} />
          </TabsContent>

          <TabsContent value="coach" className="pt-4">
            <AICoach />
          </TabsContent>
        </Tabs>
      </main>
    </div>
  );
}

export default App;