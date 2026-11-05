import React, { useEffect, useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Loader2, Search, Server, BookOpen, AlertCircle, Lock, LogOut } from "lucide-react";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const EXAMPLES_BY_CORPUS = {
  superconductors: [
    "Find papers on MgB2 with a critical temperature near 40 K",
    "What evidence is available for high temperature superconductivity in YBCO?",
    "Find papers on 2D superconductors",
    "Which materials have Tc above 80 K?",
  ],
  moire_excitons: [
    "How do electronic correlations affect interlayer exciton diffusion?",
    "How does exciton diffusion change near a Mott insulator?",
    "Compare the role of a Mott insulator and a Wigner crystal in exciton diffusivity",
    "Which documents discuss a WS2/WSe2 moire heterostructure?",
  ],
};

const DEFAULT_CORPORA = [
  {
    corpus_id: "superconductors",
    title: "Superconductivity literature",
    kind: "superconductors",
  },
];

function examplesForCorpus(corpusId) {
  return EXAMPLES_BY_CORPUS[corpusId] || EXAMPLES_BY_CORPUS.moire_excitons;
}

const SUBSCRIPT_MAP = {
  "0": "₀",
  "1": "₁",
  "2": "₂",
  "3": "₃",
  "4": "₄",
  "5": "₅",
  "6": "₆",
  "7": "₇",
  "8": "₈",
  "9": "₉",
  "+": "₊",
  "-": "₋",
  "−": "₋",
  "=": "₌",
  "(": "₍",
  ")": "₎",
  "a": "ₐ",
  "e": "ₑ",
  "h": "ₕ",
  "i": "ᵢ",
  "j": "ⱼ",
  "k": "ₖ",
  "l": "ₗ",
  "m": "ₘ",
  "n": "ₙ",
  "o": "ₒ",
  "p": "ₚ",
  "r": "ᵣ",
  "s": "ₛ",
  "t": "ₜ",
  "u": "ᵤ",
  "v": "ᵥ",
  "x": "ₓ",
};

function toSubscript(value) {
  return String(value)
    .split("")
    .map((char) => SUBSCRIPT_MAP[char] || char)
    .join("");
}

function stripHtmlTags(value) {
  return String(value)
    .replace(/<sub>(.*?)<\/sub>/gi, (_, inner) => toSubscript(inner))
    .replace(/<sup>(.*?)<\/sup>/gi, "^$1")
    .replace(/<[^>]+>/g, "");
}

function formatMaterial(value) {
  if (!value) {
    return "unknown";
  }

  return stripHtmlTags(value);
}

function formatMaterialList(materials) {
  if (!materials?.length) {
    return "unknown";
  }

  return materials.map(formatMaterial).join(", ");
}

function shouldShowFilter(name, value) {
  // matched_terms is internal parser state and is omitted from the viewer.
  if (name === "matched_terms") {
    return false;
  }

  return value !== null && value !== undefined && value !== "";
}

function formatFilterValue(value) {
  if (Array.isArray(value)) {
    return value.join(", ");
  }

  if (typeof value === "object" && value !== null) {
    return JSON.stringify(value, null, 0);
  }

  return String(value);
}

function SourceCard({ source }) {
  const chunks = source.chunks?.map((chunk) => chunk.chunk_index).join(", ");
  const isDocument = source.source_kind === "document" || source.document_id;
  const sourceLabel = isDocument ? source.document_id : source.arxiv_id;

  if (isDocument) {
    return (
      <article className="source-card">
        <div className="source-topline">
          <span className="source-id">{source.source_id}</span>
          <span className="arxiv-id">{sourceLabel}</span>
        </div>

        <h3>{source.title || "Untitled"}</h3>

        <dl className="meta-grid">
          <div>
            <dt>Year</dt>
            <dd>{source.year || "unknown"}</dd>
          </div>
          <div>
            <dt>Source</dt>
            <dd>{source.venue || source.source_kind || "document"}</dd>
          </div>
          <div>
            <dt>DOI</dt>
            <dd>{source.doi || "—"}</dd>
          </div>
          <div>
            <dt>Chunks</dt>
            <dd>{chunks || "—"}</dd>
          </div>
        </dl>

        {source.source_url && (
          <a className="source-link" href={source.source_url} target="_blank" rel="noreferrer">
            Open source
          </a>
        )}
      </article>
    );
  }

  const material = formatMaterialList(source.material);
  const tc = source.tc_K ?? "unknown";

  return (
    <article className="source-card">
      <div className="source-topline">
        <span className="source-id">{source.source_id}</span>
        <span className="arxiv-id">{source.arxiv_id}</span>
      </div>

      <h3>{source.title || "Untitled"}</h3>

      <dl className="meta-grid">
        <div>
          <dt>Material</dt>
          <dd>{material}</dd>
        </div>
        <div>
          <dt>Tc</dt>
          <dd>{tc}</dd>
        </div>
        <div>
          <dt>Dimensionality</dt>
          <dd>{source.dimensionality || "unknown"}</dd>
        </div>
        <div>
          <dt>Chunks</dt>
          <dd>{chunks || "—"}</dd>
        </div>
      </dl>
    </article>
  );
}

function FilterPill({ name, value }) {
  return (
    <span className="filter-pill">
      {name}: <b>{formatFilterValue(value)}</b>
    </span>
  );
}

export default function App() {
  const [corpusId, setCorpusId] = useState("superconductors");
  const [corpora, setCorpora] = useState(DEFAULT_CORPORA);
  const [question, setQuestion] = useState(EXAMPLES_BY_CORPUS.superconductors[0]);
  const [topK, setTopK] = useState(12);
  const [useLlm, setUseLlm] = useState(true);
  const [includeContext, setIncludeContext] = useState(false);
  const [response, setResponse] = useState(null);
  const [health, setHealth] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const [authChecked, setAuthChecked] = useState(false);
  const [user, setUser] = useState(null);
  const [loginName, setLoginName] = useState("");
  const [loginPassword, setLoginPassword] = useState("");
  const [loginLoading, setLoginLoading] = useState(false);

  const examples = useMemo(() => examplesForCorpus(corpusId), [corpusId]);

  useEffect(() => {
    async function checkSession() {
      try {
        const res = await fetch(`${API_URL}/api/me`, {
          credentials: "include",
        });

        if (res.ok) {
          setUser(await res.json());
        } else {
          setUser(null);
        }
      } catch {
        setUser(null);
      } finally {
        setAuthChecked(true);
      }
    }

    checkSession();
  }, []);

  useEffect(() => {
    async function loadCorpora() {
      try {
        const res = await fetch(`${API_URL}/api/corpora`, { credentials: "include" });
        if (!res.ok) {
          throw new Error(`HTTP ${res.status}`);
        }
        const data = await res.json();
        if (Array.isArray(data) && data.length > 0) {
          setCorpora(data);
        }
      } catch {
        setCorpora(DEFAULT_CORPORA);
      }
    }

    loadCorpora();
  }, []);

  function changeCorpus(nextCorpusId) {
    setCorpusId(nextCorpusId);
    setResponse(null);
    setQuestion(examplesForCorpus(nextCorpusId)[0]);
  }

  const detectedFilters = useMemo(() => {
    if (!response?.detected_filters) {
      return [];
    }

    return Object.entries(response.detected_filters).filter(([name, value]) =>
      shouldShowFilter(name, value)
    );
  }, [response]);

  async function checkHealth() {
    setError("");

    try {
      const res = await fetch(`${API_URL}/api/health`, { credentials: "include" });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      setHealth(await res.json());
    } catch (err) {
      setError(`Backend unavailable: ${err.message}`);
    }
  }

  async function login(event) {
    event.preventDefault();

    if (!loginName.trim() || !loginPassword) {
      setError("Enter a username and password.");
      return;
    }

    setLoginLoading(true);
    setError("");

    try {
      const res = await fetch(`${API_URL}/api/login`, {
        method: "POST",
        credentials: "include",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          username: loginName.trim(),
          password: loginPassword,
        }),
      });

      const data = await res.json();

      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`);
      }

      setUser(data);
      setLoginPassword("");
    } catch (err) {
      setError(err.message);
    } finally {
      setLoginLoading(false);
    }
  }

  async function logout() {
    try {
      await fetch(`${API_URL}/api/logout`, {
        method: "POST",
        credentials: "include",
      });
    } finally {
      setUser(null);
      setResponse(null);
      setHealth(null);
    }
  }

  async function askQuestion(event) {
    event.preventDefault();

    const cleanQuestion = question.trim();
    if (!cleanQuestion) {
      setError("Enter a question.");
      return;
    }

    setLoading(true);
    setError("");
    setResponse(null);

    try {
      const res = await fetch(`${API_URL}/api/ask`, {
        method: "POST",
        credentials: "include",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          question: cleanQuestion,
          top_k: Number(topK),
          use_llm: useLlm,
          include_context: includeContext,
          corpus_id: corpusId,
        }),
      });

      const data = await res.json();

      if (!res.ok) {
        if (res.status === 401) {
          setUser(null);
        }
        throw new Error(data.detail || `HTTP ${res.status}`);
      }

      setResponse(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  if (!authChecked) {
    return (
      <main className="app-shell auth-shell">
        <section className="auth-card">
          <Loader2 className="spin" size={24} />
          <p>Checking session...</p>
        </section>
      </main>
    );
  }

  if (!user) {
    return (
      <main className="app-shell auth-shell">
        <section className="auth-card">
          <div className="auth-icon">
            <Lock size={26} />
          </div>
          <p className="eyebrow">Restricted access</p>
          <h1>Sign in</h1>
          <p className="subtitle auth-subtitle">
            Enter the credentials configured for this local interface.
            The browser retains the authenticated session.
          </p>

          {error && (
            <section className="error-card auth-error">
              <AlertCircle size={18} />
              {error}
            </section>
          )}

          <form className="auth-form" onSubmit={login}>
            <label>
              Username
              <input
                autoComplete="username"
                value={loginName}
                onChange={(event) => setLoginName(event.target.value)}
                placeholder="admin"
              />
            </label>

            <label>
              Password
              <input
                type="password"
                autoComplete="current-password"
                value={loginPassword}
                onChange={(event) => setLoginPassword(event.target.value)}
                placeholder="••••••••"
              />
            </label>

            <button className="primary-button" type="submit" disabled={loginLoading}>
              {loginLoading ? <Loader2 className="spin" size={18} /> : <Lock size={18} />}
              {loginLoading ? "Signing in..." : "Sign in"}
            </button>
          </form>
        </section>
      </main>
    );
  }

  return (
    <main className="app-shell">
      <section className="hero">
        <div>
          <p className="eyebrow">Scientific literature</p>
          <h1>Superconductivity literature explorer</h1>
          <p className="subtitle">
            Ask a question to find relevant passages and inspect their sources.
            Enable answer generation to receive a response grounded in the retrieved evidence.
          </p>
        </div>

        <div className="hero-actions-right">
          <div className="user-pill">
            <span>{user.username}</span>
          </div>
          <button className="secondary-button" type="button" onClick={checkHealth}>
            <Server size={18} />
            Check connection
          </button>
          <button className="secondary-button" type="button" onClick={logout}>
            <LogOut size={18} />
            Sign out
          </button>
        </div>
      </section>

      {health && (
        <section className="status-card">
          <b>Backend:</b> {health.status} · embedding: {health.embedding_model} /{" "}
          {health.embedding_device} · LLM: {health.ollama_model}
        </section>
      )}

      {error && (
        <section className="error-card">
          <AlertCircle size={18} />
          {error}
        </section>
      )}

      <section className="panel">
        <form onSubmit={askQuestion}>
          <label htmlFor="question">Question</label>
          <textarea
            id="question"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            rows={5}
          />

          <div className="examples">
            {examples.map((example) => (
              <button
                key={example}
                type="button"
                onClick={() => setQuestion(example)}
              >
                {example}
              </button>
            ))}
          </div>

          <div className="controls">
            <label>
              Corpus
              <select value={corpusId} onChange={(event) => changeCorpus(event.target.value)}>
                {corpora.map((corpus) => (
                  <option key={corpus.corpus_id} value={corpus.corpus_id}>
                    {corpus.title || corpus.corpus_id}
                  </option>
                ))}
              </select>
            </label>

            <label>
              Top-K
              <input
                type="number"
                min="1"
                max="50"
                value={topK}
                onChange={(event) => setTopK(event.target.value)}
              />
            </label>

            <label className="checkbox">
              <input
                type="checkbox"
                checked={useLlm}
                onChange={(event) => setUseLlm(event.target.checked)}
              />
              Generate an answer with Ollama
            </label>

            <label className="checkbox">
              <input
                type="checkbox"
                checked={includeContext}
                onChange={(event) => setIncludeContext(event.target.checked)}
              />
              Show retrieved evidence
            </label>
          </div>

          <button className="primary-button" type="submit" disabled={loading}>
            {loading ? <Loader2 className="spin" size={18} /> : <Search size={18} />}
            {loading ? "Searching..." : "Ask"}
          </button>
        </form>
      </section>

      {response && (
        <>
          <section className="answer-card">
            <div className="section-title">
              <BookOpen size={20} />
              <h2>Answer</h2>
            </div>

            <div className="answer-text markdown-body">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>
                {response.answer}
              </ReactMarkdown>
            </div>

            {detectedFilters.length > 0 && (
              <div className="filters">
                {detectedFilters.map(([name, value]) => (
                  <FilterPill key={name} name={name} value={value} />
                ))}
                {response.used_fallback && (
                  <span className="fallback-pill">Search repeated with relaxed filters</span>
                )}
              </div>
            )}
          </section>

          <section className="sources-section">
            <h2>Sources</h2>
            <div className="sources-grid">
              {response.sources.map((source) => (
                <SourceCard key={source.source_id} source={source} />
              ))}
            </div>
          </section>

          {response.context && (
            <section className="context-card">
              <h2>Retrieved evidence</h2>
              <pre>{response.context}</pre>
            </section>
          )}
        </>
      )}
    </main>
  );
}
