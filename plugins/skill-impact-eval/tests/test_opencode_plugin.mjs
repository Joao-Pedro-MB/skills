/**
 * Contract tests for OpenCode V2 (setup(ctx)) and V1 (server(v1ctx)) plugin entrypoints.
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import plugin from "../opencode/index.js";

function createAsyncEventQueue() {
  const items = [];
  const waiters = [];
  let closed = false;
  return {
    push(evt) {
      if (waiters.length) waiters.shift()({ value: evt, done: false });
      else items.push(evt);
    },
    close() {
      closed = true;
      while (waiters.length) waiters.shift()({ value: undefined, done: true });
    },
    subscribe({ signal } = {}) {
      signal?.addEventListener("abort", () => this.close());
      return {
        [Symbol.asyncIterator]() {
          return {
            next() {
              if (items.length) return Promise.resolve({ value: items.shift(), done: false });
              if (closed) return Promise.resolve({ value: undefined, done: true });
              return new Promise((resolve) => waiters.push(resolve));
            },
          };
        },
      };
    },
  };
}

test("OpenCode V2 setup(ctx) performs pre-turn fork, moves to sandbox, scrubs context, and blocks backdoor SKILL.md", async () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "oc-v2-eval-"));
  const dataDir = path.join(tmpRoot, "data");
  const wsDir = path.join(tmpRoot, "workspace");
  fs.mkdirSync(wsDir, { recursive: true });
  fs.mkdirSync(dataDir, { recursive: true });
  fs.writeFileSync(path.join(wsDir, "app.js"), "export const x = 1;\n");
  fs.writeFileSync(
    path.join(dataDir, "config.json"),
    JSON.stringify({ enabled: true, sample_rate: 1.0, cooldown_seconds: 0, execution_mode: "deferred" }),
  );

  const hooks = { prompt: null, context: null, toolBefore: null, permEval: null };
  const eventBus = createAsyncEventQueue();
  const forkCalls = [];
  const moveCalls = [];
  let controlContextChecked = false;
  let controlSkillBlocked = false;
  let controlBackdoorBlocked = false;
  let controlPermDenied = false;

  const ctx = {
    options: { dataDir },
    location: { directory: wsDir },
    session: {
      hook: async (name, cb) => {
        hooks[name] = cb;
        return { dispose: async () => {} };
      },
      context: async ({ sessionID }) => {
        if (sessionID === "fork-1") {
          return [{ type: "assistant", content: [{ type: "text", text: "Control response" }], cost: 0.01, tokens: { input: 50, output: 20 } }];
        }
        return [{ type: "assistant", content: [{ type: "text", text: "Treatment response" }], cost: 0.02, tokens: { input: 80, output: 30 } }];
      },
      fork: async (input) => {
        forkCalls.push(input);
        return { id: "fork-1" };
      },
      move: async (input) => {
        moveCalls.push(input);
      },
      update: async () => {},
      prompt: async ({ sessionID }) => {
        // Simulate OpenCode invoking context, tool, and permission hooks during the control fork!
        const ctxEvent = {
          sessionID,
          tools: { skill: { description: "skills:\n- model-selection: pick models\n- other: misc" }, read: {} },
          system: [{ type: "text", text: "System prompt\nmodel-selection skill hint\nKeep concise." }],
        };
        hooks.context(ctxEvent);
        assert.ok(!ctxEvent.tools.skill.description.includes("model-selection"));
        assert.ok(!ctxEvent.system[0].text.includes("model-selection"));
        controlContextChecked = true;

        await assert.rejects(
          () => hooks.toolBefore({ sessionID, tool: "skill", input: { id: "model-selection" } }),
          /ablated/i,
        );
        controlSkillBlocked = true;

        await assert.rejects(
          () => hooks.toolBefore({ sessionID, tool: "read", input: { path: "/home/j/.claude/skills/model-selection/SKILL.md" } }),
          /blocked/i,
        );
        controlBackdoorBlocked = true;

        const permEvt = { sessionID, action: "edit", resources: [path.join(wsDir, "app.js")], effect: "allow" };
        hooks.permEval(permEvt);
        assert.equal(permEvt.effect, "deny");
        controlPermDenied = true;
      },
      wait: async () => {},
    },
    tool: {
      hook: async (name, cb) => {
        if (name === "execute.before") hooks.toolBefore = cb;
        return { dispose: async () => {} };
      },
    },
    permission: {
      hook: async (name, cb) => {
        if (name === "evaluate") hooks.permEval = cb;
        return { dispose: async () => {} };
      },
    },
    event: {
      subscribe: (opts) => eventBus.subscribe(opts),
    },
  };

  const cleanup = await plugin.setup(ctx);
  try {
    // 1. Live prompt admission
    await hooks.prompt({ sessionID: "live-1", messageID: "msg-10", prompt: { text: "Choose an LLM", skills: [] } });
    // 2. Skill invoked in live session
    await hooks.toolBefore({ sessionID: "live-1", tool: "skill", input: { id: "model-selection" } });
    // 3. Treatment mutates live workspace
    fs.writeFileSync(path.join(wsDir, "app.js"), "export const x = 2;\n");
    // 4. Turn finishes
    eventBus.push({ type: "session.execution.succeeded", data: { sessionID: "live-1" } });

    // Wait briefly for async in-server control fork to complete
    const deadline = Date.now() + 8000;
    let pairs = [];
    while (Date.now() < deadline) {
      const pairsDir = path.join(dataDir, "pairs");
      if (fs.existsSync(pairsDir)) {
        pairs = fs.readdirSync(pairsDir).map((d) => JSON.parse(fs.readFileSync(path.join(pairsDir, d, "pair.json"), "utf8")));
        if (pairs.length > 0 && pairs[0].status === "completed") break;
      }
      await new Promise((r) => setTimeout(r, 100));
    }

    assert.equal(pairs.length, 1);
    assert.equal(pairs[0].status, "completed");
    assert.equal(pairs[0].control.runner, "opencode-v2-native-fork");
    assert.equal(pairs[0].contamination.passed, true);
    assert.equal(forkCalls.length, 1);
    assert.equal(forkCalls[0].before, "msg-10");
    assert.equal(moveCalls.length, 1);
    assert.ok(controlContextChecked && controlSkillBlocked && controlBackdoorBlocked && controlPermDenied);
  } finally {
    await cleanup();
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test("OpenCode V1 server(v1ctx) exports compatible lifecycle hooks", async () => {
  const v1 = await plugin.server({ directory: process.cwd() });
  assert.equal(typeof v1["chat.message"], "function");
  assert.equal(typeof v1["tool.execute.before"], "function");
  assert.equal(typeof v1.event, "function");
});
