/**
 * Counterfactual skill impact evaluation plugin for OpenCode V2 (setup(ctx)) and V1 (server(v1ctx)).
 *
 * Zero external npm dependencies: bridges OpenCode session/tool/permission hooks to the shared
 * Python core engine (../scripts/skill_eval.py) and uses OpenCode's native in-server fork & move
 * APIs for exact pre-turn counterfactual control execution inside an isolated workspace sandbox.
 */

import { execFile } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PLUGIN_ROOT = path.resolve(__dirname, "..");
const CLI_PATH = path.join(PLUGIN_ROOT, "scripts", "skill_eval.py");

const SKILL_TOOLS = new Set(["skill", "Skill", "skill_view", "skills_list", "skill_manage"]);
const READ_TOOLS = new Set(["read", "grep", "glob", "shell", "bash", "list"]);
const WRITE_TOOLS = new Set(["write", "edit", "patch", "apply_patch"]);
const SKILL_DIR_MARKERS = [
  "/.claude/skills",
  "/.agents/skills",
  "/.hermes/skills",
  "/.opencode/skills",
  "/.config/opencode/skills",
];
const EXTERNAL_MUTATION_RE =
  /\b(?:git\s+(?:-[^\s]+\s+)*push|gh\s+(?:pr|issue|release)\s+(?:create|merge|close|edit|comment|delete)|(?:npm|pnpm|yarn|cargo|poetry)\s+publish|twine\s+upload|(?:terraform|tofu)\s+(?:apply|destroy)|kubectl\s+(?:apply|delete|patch|replace)|docker\s+push|aws\s+\S+\s+(?:create|delete|put|update|deploy|terminate|invoke|publish|send))\b/i;

function normalizeSkill(raw) {
  const s = String(raw || "").trim().toLowerCase();
  const afterColon = s.includes(":") ? s.split(":").pop() : s;
  return afterColon.includes("/") ? afterColon.split("/").pop() : afterColon;
}

function runEngine(subcommand, payload, options = {}) {
  const args = [CLI_PATH];
  const dataDir = options.dataDir || process.env.SKILL_EVAL_DATA_DIR;
  if (dataDir) {
    args.push("--data-dir", dataDir);
  }
  args.push(subcommand);

  return new Promise((resolve) => {
    const child = execFile(
      process.env.SKILL_EVAL_PYTHON || "python3",
      args,
      { timeout: 30_000, maxBuffer: 8 * 1024 * 1024 },
      (err, stdout) => {
        if (err) {
          resolve({ ok: false, error: err.message });
          return;
        }
        try {
          resolve(JSON.parse(stdout || "{}"));
        } catch {
          resolve({ ok: false, error: "invalid_json" });
        }
      },
    );
    child.stdin?.end(JSON.stringify(payload ?? {}));
  });
}

function collectStrings(value, out = []) {
  if (typeof value === "string") {
    out.push(value);
  } else if (Array.isArray(value)) {
    for (const item of value) collectStrings(item, out);
  } else if (value && typeof value === "object") {
    for (const v of Object.values(value)) collectStrings(v, out);
  }
  return out;
}

function checkControlToolBlock(toolName, toolInput, policy) {
  const name = String(toolName || "");
  const blocked = new Set((policy.blockedSkills || []).map(normalizeSkill));
  const scope = policy.ablationScope || "target_skills";

  if (SKILL_TOOLS.has(name)) {
    if (scope === "all_skills" || blocked.size === 0) {
      return `Tool '${name}' is disabled in control evaluation arm`;
    }
    const req = normalizeSkill(toolInput?.id ?? toolInput?.name ?? toolInput?.skill ?? "");
    if (!req || blocked.has(req)) {
      return `Skill '${req || "target"}' is ablated in this control evaluation arm`;
    }
  }

  const strings = collectStrings(toolInput);
  if (READ_TOOLS.has(name)) {
    for (const text of strings) {
      const lower = text.replace(/\\/g, "/").toLowerCase();
      if (scope === "all_skills" || blocked.size === 0) {
        if (lower.includes("skill.md") || SKILL_DIR_MARKERS.some((m) => lower.includes(m))) {
          return "Backdoor SKILL.md or skill directory access is blocked in control evaluation arm";
        }
      } else {
        for (const sk of blocked) {
          if (lower.includes(sk) && (lower.includes("skill") || SKILL_DIR_MARKERS.some((m) => lower.includes(m)))) {
            return `Backdoor access to ablated skill '${sk}' is blocked in control evaluation arm`;
          }
        }
      }
    }
  }

  if (WRITE_TOOLS.has(name) && policy.sandboxDir) {
    const sandboxResolved = path.resolve(policy.sandboxDir);
    for (const key of ["file_path", "path", "filePath", "target"]) {
      const target = toolInput?.[key];
      if (typeof target === "string" && target) {
        const resolved = path.resolve(sandboxResolved, target);
        if (!resolved.startsWith(sandboxResolved) && !resolved.startsWith("/tmp")) {
          return `Write target '${resolved}' escapes control sandbox '${sandboxResolved}'`;
        }
      }
    }
  }

  if (policy.blockExternalSideEffects !== false && (name === "shell" || name === "bash")) {
    const cmd = String(toolInput?.command ?? toolInput?.cmd ?? "");
    if (EXTERNAL_MUTATION_RE.test(cmd)) {
      return "Irreversible external side-effect command is blocked in control evaluation arm";
    }
  }

  return null;
}

function scrubSystemForControl(systemParts, policy) {
  if (!Array.isArray(systemParts)) return;
  const blocked = new Set((policy.blockedSkills || []).map(normalizeSkill));
  const scope = policy.ablationScope || "target_skills";
  for (const part of systemParts) {
    if (!part || typeof part.text !== "string") continue;
    if (scope === "all_skills" || blocked.size === 0) {
      part.text = part.text.replace(/<available_skills>[\s\S]*?<\/available_skills>/gi, "");
    } else {
      for (const sk of blocked) {
        const lineRe = new RegExp(`^.*\\b${sk.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b.*$`, "gim");
        part.text = part.text.replace(lineRe, "");
      }
    }
  }
}

function summarizeOpenCodeMessages(messages, afterCount = 0) {
  const slice = Array.isArray(messages) ? messages.slice(afterCount) : [];
  const texts = [];
  const toolCalls = [];
  const tokens = { input: 0, output: 0, cache_read: 0, reasoning: 0 };
  let costUsd = 0;

  for (const msg of slice) {
    if (!msg || typeof msg !== "object") continue;
    if (msg.type === "assistant" || msg.role === "assistant") {
      if (typeof msg.cost === "number") costUsd += msg.cost;
      if (msg.tokens && typeof msg.tokens === "object") {
        tokens.input += Number(msg.tokens.input || 0);
        tokens.output += Number(msg.tokens.output || 0);
        tokens.cache_read += Number(msg.tokens.cache_read || 0);
        tokens.reasoning += Number(msg.tokens.reasoning || 0);
      }
      const parts = Array.isArray(msg.content) ? msg.content : Array.isArray(msg.parts) ? msg.parts : [];
      for (const p of parts) {
        if (!p || typeof p !== "object") continue;
        if (p.type === "text" && typeof p.text === "string" && p.text.trim()) {
          texts.push(p.text.trim());
        } else if (p.type === "tool") {
          toolCalls.push({
            name: p.name || "",
            input: p.state?.input || p.input || {},
            status: p.state?.status || "completed",
          });
        }
      }
    }
  }
  return {
    assistant_response: texts.join("\n\n").trim(),
    tool_calls: toolCalls,
    tokens,
    cost_usd: costUsd,
  };
}

/**
 * OpenCode V2 server plugin entrypoint: setup(ctx)
 */
async function setup(ctx) {
  if (process.env.SKILL_EVAL_ARM === "control" || process.env.SKILL_EVAL_DISABLED === "1") {
    return () => {};
  }

  const options = ctx.options || {};
  const dataDir = options.dataDir || process.env.SKILL_EVAL_DATA_DIR;
  const controlSessions = new Map(); // forkSessionID -> policy
  const liveSessions = new Map(); // liveSessionID -> { preTurnCount, triggerMessageID, liveDir }
  const registrations = [];
  const abortController = new AbortController();

  // 1. Prompt admission: capture pre-turn workspace snapshot & pre-turn message boundary
  if (ctx.session?.hook) {
    registrations.push(
      await ctx.session.hook("prompt", async (event) => {
        const sessionID = event.sessionID;
        if (!sessionID || controlSessions.has(sessionID)) return;

        const existingMsgs = ctx.session.context ? await ctx.session.context({ sessionID }).catch(() => []) : [];
        const liveDir = ctx.location?.directory || process.cwd();
        const explicitSkills = Array.isArray(event.prompt?.skills)
          ? event.prompt.skills.map((s) => (typeof s === "string" ? s : s?.id || s?.name)).filter(Boolean)
          : [];

        liveSessions.set(sessionID, {
          preTurnCount: Array.isArray(existingMsgs) ? existingMsgs.length : 0,
          triggerMessageID: event.messageID || null,
          liveDir,
        });

        await runEngine(
          "_turn-start",
          {
            harness: "opencode",
            session_id: sessionID,
            cwd: liveDir,
            prompt: String(event.prompt?.text || ""),
            pre_turn_messages: Array.isArray(existingMsgs) ? existingMsgs : [],
            trigger_message_id: event.messageID || null,
            explicit_skills: explicitSkills,
          },
          { dataDir },
        );
      }),
    );

    // 2. Model context hook: strip skill tool & blocked skill entries from control sessions
    registrations.push(
      await ctx.session.hook("context", (event) => {
        const policy = controlSessions.get(event.sessionID);
        if (!policy) return;
        if (event.tools && typeof event.tools === "object") {
          if (policy.ablationScope === "all_skills" || (policy.blockedSkills || []).length === 0) {
            delete event.tools.skill;
          } else if (event.tools.skill && typeof event.tools.skill.description === "string") {
            for (const sk of policy.blockedSkills) {
              const re = new RegExp(`^.*\\b${sk.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b.*$`, "gim");
              event.tools.skill.description = event.tools.skill.description.replace(re, "");
            }
          }
        }
        scrubSystemForControl(event.system, policy);
      }),
    );
  }

  // 3. Tool hook: record skill invocations on live turns; enforce hard isolation on control sessions
  if (ctx.tool?.hook) {
    registrations.push(
      await ctx.tool.hook("execute.before", async (event) => {
        const sessionID = event.sessionID;
        const policy = controlSessions.get(sessionID);
        if (policy) {
          const denial = checkControlToolBlock(event.tool, event.input, policy);
          if (denial) {
            throw new Error(`[skill-impact-eval control] ${denial}`);
          }
          return;
        }
        if (!sessionID) return;
        if (event.tool === "skill") {
          const sk = event.input?.id ?? event.input?.name ?? "";
          if (sk) {
            await runEngine(
              "_record-skill",
              { harness: "opencode", session_id: sessionID, skill_name: String(sk), invocation_mode: "autonomous_tool" },
              { dataDir },
            );
          }
        } else {
          await runEngine(
            "_record-tool",
            { harness: "opencode", session_id: sessionID, tool_name: String(event.tool || ""), tool_input: event.input || {} },
            { dataDir },
          );
        }
      }),
    );
  }

  // 4. Permission hook: deny live-checkout writes and SKILL.md reads in control sessions
  if (ctx.permission?.hook) {
    registrations.push(
      await ctx.permission.hook("evaluate", (event) => {
        const policy = controlSessions.get(event.sessionID);
        if (!policy) return;
        const resources = Array.isArray(event.resources) ? event.resources : [];
        for (const res of resources) {
          const lower = String(res || "").replace(/\\/g, "/").toLowerCase();
          if (lower.includes("skill.md") || SKILL_DIR_MARKERS.some((m) => lower.includes(m))) {
            event.effect = "deny";
            event.message = "[skill-impact-eval control] Skill file access denied";
            return;
          }
          if (
            (event.action === "edit" || event.action === "write") &&
            policy.liveDir &&
            policy.sandboxDir &&
            String(res).startsWith(policy.liveDir) &&
            !String(res).startsWith(policy.sandboxDir)
          ) {
            event.effect = "deny";
            event.message = "[skill-impact-eval control] Edits to live checkout are denied";
            return;
          }
        }
      }),
    );
  }

  async function runNativeControlFork(liveSessionID, meta, turnEndRes) {
    const pairID = turnEndRes.pair_id;
    const sandboxDir = turnEndRes.sandbox_cwd;
    const blockedSkills = turnEndRes.skills_invoked || [];
    const ablationScope = turnEndRes.ablation_scope || "target_skills";
    const canonicalPrompt = turnEndRes.canonical_prompt || "";
    const startedAt = Date.now();

    let forkSessionID = null;
    try {
      const forkPayload = { sessionID: liveSessionID };
      if (meta.triggerMessageID) {
        forkPayload.before = meta.triggerMessageID;
      }
      const forked = await ctx.session.fork(forkPayload);
      forkSessionID = forked?.id || forked?.sessionID;
      if (!forkSessionID) {
        throw new Error("ctx.session.fork did not return a forked session id");
      }

      controlSessions.set(forkSessionID, {
        pairID,
        sandboxDir,
        liveDir: meta.liveDir,
        blockedSkills,
        ablationScope,
        blockExternalSideEffects: true,
      });

      if (ctx.session.move) {
        await ctx.session.move({ sessionID: forkSessionID, directory: sandboxDir });
      }
      if (ctx.session.update) {
        await ctx.session.update({
          sessionID: forkSessionID,
          title: `[skill-eval control] ${pairID}`,
          permissions: meta.liveDir
            ? [{ action: "edit", resource: `${meta.liveDir}/**`, effect: "deny" }]
            : undefined,
        });
      }

      const preForkMsgs = ctx.session.context ? await ctx.session.context({ sessionID: forkSessionID }).catch(() => []) : [];
      const preForkCount = Array.isArray(preForkMsgs) ? preForkMsgs.length : 0;

      await ctx.session.prompt({ sessionID: forkSessionID, text: canonicalPrompt });
      if (ctx.session.wait) {
        await ctx.session.wait({ sessionID: forkSessionID });
      }

      const postForkMsgs = ctx.session.context ? await ctx.session.context({ sessionID: forkSessionID }).catch(() => []) : [];
      const summary = summarizeOpenCodeMessages(postForkMsgs, preForkCount);

      await runEngine(
        "_finalize-control",
        {
          pair_id: pairID,
          control_result: {
            status: "completed",
            exit_code: 0,
            duration_ms: Date.now() - startedAt,
            fork_session_id: forkSessionID,
            runner: "opencode-v2-native-fork",
            ...summary,
          },
        },
        { dataDir },
      );
    } catch (err) {
      await runEngine(
        "_finalize-control",
        {
          pair_id: pairID,
          control_result: {
            status: "failed",
            exit_code: 1,
            duration_ms: Date.now() - startedAt,
            fork_session_id: forkSessionID,
            runner: "opencode-v2-native-fork",
            stderr_tail: String(err?.message || err),
          },
        },
        { dataDir },
      );
    } finally {
      if (forkSessionID) {
        controlSessions.delete(forkSessionID);
      }
    }
  }

  // 5. Event stream: observe skill activation and turn completion
  if (ctx.event?.subscribe) {
    void (async () => {
      try {
        const stream = ctx.event.subscribe({
          types: [
            "session.skill.activated",
            "session.execution.succeeded",
            "session.execution.failed",
            "session.execution.interrupted",
          ],
          signal: abortController.signal,
        });
        for await (const evt of stream) {
          const type = evt?.type;
          const data = evt?.data || evt?.properties || {};
          const sessionID = data.sessionID;
          if (!sessionID || controlSessions.has(sessionID)) continue;

          if (type === "session.skill.activated") {
            const sk = data.id || data.name || "";
            if (sk) {
              await runEngine(
                "_record-skill",
                { harness: "opencode", session_id: sessionID, skill_name: String(sk), invocation_mode: "event" },
                { dataDir },
              );
            }
          } else if (type === "session.execution.succeeded") {
            const meta = liveSessions.get(sessionID) || { preTurnCount: 0, triggerMessageID: null, liveDir: ctx.location?.directory || process.cwd() };
            const allMsgs = ctx.session?.context ? await ctx.session.context({ sessionID }).catch(() => []) : [];
            const summary = summarizeOpenCodeMessages(allMsgs, meta.preTurnCount);
            const hasNativeFork = typeof ctx.session?.fork === "function";

            const res = await runEngine(
              "_turn-end",
              {
                harness: "opencode",
                session_id: sessionID,
                completed: true,
                defer_runner: hasNativeFork,
                ...summary,
              },
              { dataDir },
            );

            if (res?.sampled && hasNativeFork && res.pair_id) {
              void runNativeControlFork(sessionID, meta, res);
            }
          }
        }
      } catch {
        // Stream aborted during plugin dispose
      }
    })();
  }

  return async () => {
    abortController.abort();
    for (const reg of registrations) {
      try {
        await reg?.dispose?.();
      } catch {
        // ignore
      }
    }
    controlSessions.clear();
    liveSessions.clear();
  };
}

/**
 * OpenCode V1 server plugin compatibility entrypoint: server(v1ctx)
 */
async function server(v1ctx = {}) {
  if (process.env.SKILL_EVAL_ARM === "control" || process.env.SKILL_EVAL_DISABLED === "1") {
    return {};
  }
  const dataDir = process.env.SKILL_EVAL_DATA_DIR;
  const cwd = v1ctx.directory || v1ctx.worktree || process.cwd();
  const controlSessions = new Set();

  return {
    "chat.message": async ({ sessionID, message }) => {
      if (!sessionID || controlSessions.has(sessionID)) return;
      const text = typeof message === "string" ? message : message?.content || message?.text || "";
      await runEngine(
        "_turn-start",
        { harness: "opencode", session_id: sessionID, cwd, prompt: String(text) },
        { dataDir },
      );
    },
    "tool.execute.before": async (input, output) => {
      const sessionID = input?.sessionID;
      const tool = input?.tool;
      const args = output?.args || input?.args || {};
      if (!sessionID || controlSessions.has(sessionID)) return;
      if (tool === "skill") {
        const sk = args.id || args.name || "";
        if (sk) {
          await runEngine(
            "_record-skill",
            { harness: "opencode", session_id: sessionID, skill_name: String(sk), invocation_mode: "autonomous_tool" },
            { dataDir },
          );
        }
      } else {
        await runEngine(
          "_record-tool",
          { harness: "opencode", session_id: sessionID, tool_name: String(tool || ""), tool_input: args },
          { dataDir },
        );
      }
    },
    event: async ({ event }) => {
      const type = event?.type;
      const sessionID = event?.properties?.sessionID;
      if (type !== "session.idle" || !sessionID || controlSessions.has(sessionID)) return;
      await runEngine(
        "_turn-end",
        { harness: "opencode", session_id: sessionID, completed: true },
        { dataDir },
      );
    },
  };
}

export default {
  id: "skill-impact-eval",
  setup,
  server,
};
