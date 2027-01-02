const React = require('react');
const { buildPrompt, buildPreviewPrompt, taskDefaults, taskYamlTemplate, readTaskYaml, yamlSizeLimit } = require('./form.cjs');
const h = React.createElement;
// Only receipts already authorized for closure survive a form remount. No credentials.
const pendingClosures = new Map();
const unknownClosures = new Map();
const closingReceipts = new Map();
// Ephemeral correlation only: no draft, credentials or browser persistence.
// The original host conversation owns durable requests and tool receipts.
const previewRequests = new Map();
const previewListeners = new Map();

function previewRequestId() {
  // getRandomValues is available on LAN HTTP origins, unlike randomUUID.
  const bytes = globalThis.crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, value => value.toString(16).padStart(2, '0')).join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

function publishPreview(sessionId, request) {
  if (request) previewRequests.set(sessionId, request);
  else previewRequests.delete(sessionId);
  for (const listener of previewListeners.get(sessionId) || []) listener(request ? { ...request } : null);
}
const connectionFields = ['execution', 'repository', 'host', 'sshPort', 'sshUser', 'authType', 'privateKey',
  'password', 'passphrase', 'sshFingerprint', 'benchmark', 'quality'];

function queuedClosures(sessionId) {
  return pendingClosures.get(sessionId) || new Set();
}

function removeReceipt(records, sessionId, connectionId) {
  records.get(sessionId)?.delete(connectionId);
  if (!records.get(sessionId)?.size) records.delete(sessionId);
}

const styles = `
.irsi-open { font: inherit; padding: 5px 10px; border: 1px solid color-mix(in srgb, currentColor 20%, transparent); border-radius: 7px; background: transparent; color: inherit; cursor: pointer; }
.irsi-dialog { -webkit-app-region: no-drag; width: min(720px, calc(100vw - 28px)); max-height: calc(100dvh - 40px); padding: 0; border: 1px solid color-mix(in srgb, CanvasText 20%, transparent); border-radius: 14px; background: Canvas; color: CanvasText; color-scheme: light dark; font: 14px/1.5 system-ui, sans-serif; }
.irsi-dialog::backdrop { background: #0008; }
.irsi-dialog * { box-sizing: border-box; }
.irsi-dialog header { display: flex; justify-content: space-between; align-items: start; gap: 16px; padding: 20px 22px 12px; }
.irsi-dialog h2 { margin: 0; font-size: 20px; }
.irsi-dialog p { margin: 5px 0 0; opacity: .75; }
.irsi-dialog button { font: inherit; cursor: pointer; border: 1px solid color-mix(in srgb, currentColor 24%, transparent); border-radius: 7px; background: transparent; color: inherit; padding: 7px 12px; }
.irsi-dialog button:disabled { cursor: default; opacity: .55; }
.irsi-dialog form { padding: 0 22px 20px; }
.irsi-section { margin: 0 0 16px; padding: 12px; min-width: 0; border: 1px solid color-mix(in srgb, currentColor 20%, transparent); border-radius: 8px; }
.irsi-section > legend { padding: 0 6px; font-weight: 650; }
.irsi-section > p { margin: 0 0 10px; }
.irsi-fields { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px 16px; }
.irsi-field { display: flex; flex-direction: column; gap: 5px; min-width: 0; }
.irsi-wide { grid-column: 1 / -1; }
.irsi-field input, .irsi-field select, .irsi-field textarea { width: 100%; min-width: 0; font: inherit; color: inherit; background: Canvas; border: 1px solid color-mix(in srgb, currentColor 24%, transparent); border-radius: 7px; padding: 8px 10px; }
.irsi-field textarea { resize: vertical; min-height: 72px; }
.irsi-dialog details { margin-top: 16px; }
.irsi-dialog summary { cursor: pointer; padding: 5px 0; }
.irsi-yaml { margin-bottom: 16px; }
.irsi-yaml details { margin-top: 6px; }
.irsi-yaml pre { margin: 8px 0; }
.irsi-dialog details .irsi-fields { margin-top: 9px; }
.irsi-preview { white-space: pre-wrap; overflow-wrap: anywhere; font: 12px/1.6 ui-monospace, monospace; padding: 12px; background: color-mix(in srgb, CanvasText 5%, Canvas); border-radius: 8px; }
.irsi-actions { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; margin-top: 18px; }
.irsi-actions span { opacity: .7; font-size: 12px; }
.irsi-dialog .irsi-start { background: #315ec7; border-color: #315ec7; color: white; padding: 9px 18px; }
.irsi-message { padding: 10px 0 0; }
.irsi-error { color: light-dark(#a22626, #ffb6b6); }
.irsi-remote { margin: 4px 0; padding: 12px; border: 1px solid color-mix(in srgb, currentColor 20%, transparent); border-radius: 8px; min-width: 0; }
.irsi-remote > button { margin-top: 10px; }
.irsi-fingerprint { display: block; overflow-wrap: anywhere; margin: 6px 0; }
@media(max-width: 520px) { .irsi-fields { grid-template-columns: 1fr; } .irsi-field { grid-column: 1; } .irsi-dialog header { padding: 15px; } .irsi-dialog form { padding: 0 15px 15px; } .irsi-field input, .irsi-field select, .irsi-field textarea { font-size: 16px; } }
`;

function IterationForm({ sessionId, useSession, useSessions, useAccess, submitPrompt, remoteRequest }) {
  const cwd = useSessions(state => state.byId[sessionId]?.cwd || '');
  const session = useSession(state => state);
  const canSend = useAccess('session/prompt');
  const [open, setOpen] = React.useState(false);
  const [form, setForm] = React.useState({
    ...taskDefaults(cwd),
    host: '', sshPort: '22', sshUser: '', authType: 'key', privateKey: '', password: '',
    passphrase: '', sshFingerprint: '',
  });
  const [error, setError] = React.useState('');
  const [sending, setSending] = React.useState(false);
  const [sent, setSent] = React.useState(false);
  const [connection, setConnection] = React.useState(null);
  const [connectionState, setConnectionState] = React.useState(null);
  const [testing, setTesting] = React.useState(false);
  const [uncertain, setUncertain] = React.useState(false);
  const [closeState, setCloseState] = React.useState(queuedClosures(sessionId).size ? 'failed' : 'idle');
  const [forgetId, setForgetId] = React.useState(null);
  const [importing, setImporting] = React.useState(false);
  const [yamlMessage, setYamlMessage] = React.useState(null);
  const [previewRequest, setPreviewRequest] = React.useState(previewRequests.get(sessionId) || null);
  const [previewError, setPreviewError] = React.useState('');
  const [previewRecovery, setPreviewRecovery] = React.useState(false);
  const dialog = React.useRef(null);
  const inFlight = React.useRef(false);
  const sentOnce = React.useRef(false);
  const mounted = React.useRef(true);
  const testAbort = React.useRef(null);
  const keyInput = React.useRef(null);
  const connectionRef = React.useRef(null);
  const connectionHandoff = React.useRef('owned');
  const closeAttempt = React.useRef(null);
  const forgetSelection = React.useRef(null);
  const yamlImport = React.useRef(false);

  function abandonConnection(receipt) {
    if (!receipt || connectionRef.current !== receipt) return;
    const pending = closeAttempt.current?.pending;
    closeReceipt(receipt).then(closed => {
      // Cleanup may join an edit's in-flight close. Retry once if that attempt fails.
      if (pending && !closed) closeReceipt(receipt);
    });
  }

  async function closeReceipt(receipt) {
    if (!receipt) return true;
    if (!pendingClosures.has(sessionId)) pendingClosures.set(sessionId, new Set());
    pendingClosures.get(sessionId).add(receipt.connectionId);
    removeReceipt(unknownClosures, sessionId, receipt.connectionId);
    if (forgetSelection.current?.connectionId === receipt.connectionId) {
      forgetSelection.current = null;
      if (mounted.current) setForgetId(null);
    }
    if (closeAttempt.current?.pending) {
      const pending = closeAttempt.current;
      const closed = await pending.promise;
      return pending.connectionId === receipt.connectionId ? closed : closeReceipt(receipt);
    }
    const attempt = { connectionId: receipt.connectionId, pending: true, promise: null };
    closeAttempt.current = attempt;
    if (mounted.current) setCloseState('closing');
    attempt.promise = (async () => {
      if (!closingReceipts.has(sessionId)) closingReceipts.set(sessionId, new Map());
      const requests = closingReceipts.get(sessionId);
      const request = requests.get(receipt.connectionId) || { pending: 0 };
      const token = {};
      request.latest = token;
      request.pending += 1;
      requests.set(receipt.connectionId, request);
      try {
        const result = await remoteRequest({ action: 'close', sessionId, connectionId: receipt.connectionId });
        if (!['closed', 'already_closed'].includes(result?.status)) {
          const error = new Error('close_unconfirmed');
          if (result?.status === 'error') error.code = result.code;
          throw error;
        }
        removeReceipt(pendingClosures, sessionId, receipt.connectionId);
        removeReceipt(unknownClosures, sessionId, receipt.connectionId);
        if (connectionRef.current === receipt) {
          connectionRef.current = null;
          connectionHandoff.current = 'owned';
          sentOnce.current = false;
          if (mounted.current) {
            setConnection(null);
            setConnectionState(null);
            setUncertain(false);
            setSent(false);
          }
        }
        if (mounted.current) {
          setCloseState(queuedClosures(sessionId).size ? 'failed' : 'idle');
          setError(queuedClosures(sessionId).size ? '仍有旧远程连接待确认断开，请继续重试。'
            : '远程连接已断开。再次提交前请重新测试连接。');
        }
        if (closeAttempt.current === attempt) closeAttempt.current = null;
        return true;
      } catch (failure) {
        if (request.latest === token) {
          removeReceipt(unknownClosures, sessionId, receipt.connectionId);
          if (failure?.code === 'unknown_receipt' && queuedClosures(sessionId).has(receipt.connectionId)) {
            if (!unknownClosures.has(sessionId)) unknownClosures.set(sessionId, new Map());
            unknownClosures.get(sessionId).set(receipt.connectionId, token);
          }
        }
        if (mounted.current) {
          setCloseState('failed');
          setError('尚未确认远程连接已断开。连接标识已保留，请重试断开；确认前不能修改连接或提交任务。');
        }
        return false;
      } finally {
        attempt.pending = false;
        request.pending -= 1;
        if (!request.pending) removeReceipt(closingReceipts, sessionId, receipt.connectionId);
      }
    })();
    return attempt.promise;
  }

  React.useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      testAbort.current?.abort();
      if (connectionHandoff.current === 'owned' || closeAttempt.current) abandonConnection(connectionRef.current);
    };
  }, []);
  React.useEffect(() => {
    setForm(value => value.repository || value.execution === 'remote' ? value : { ...value, repository: cwd });
  }, [cwd]);
  React.useEffect(() => {
    if (open && !dialog.current.open) dialog.current.showModal();
    if (!open && dialog.current.open) dialog.current.close();
  }, [open]);
  React.useEffect(() => {
    if (!previewListeners.has(sessionId)) previewListeners.set(sessionId, new Set());
    const listeners = previewListeners.get(sessionId);
    listeners.add(setPreviewRequest);
    setPreviewRequest(previewRequests.get(sessionId) || null);
    return () => {
      listeners.delete(setPreviewRequest);
      if (!listeners.size) previewListeners.delete(sessionId);
    };
  }, [sessionId]);

  const previewPending = previewRequest?.state === 'pending';
  const blocked = previewPending || sending || sent || testing || importing || uncertain || closeState !== 'idle' || !canSend || session.running || session.removed
    || session.openState !== 'open' || session.pendingSubmissions.length > 0
    || (form.execution === 'remote' && !connection);
  const protectedConnection = uncertain || (form.execution === 'remote' && sent);
  const lockedConnection = protectedConnection || closeState !== 'idle';
  const previewBlocked = form.execution !== 'local' || Boolean(previewRequest) || sending || testing || importing
    || lockedConnection || !canSend || session.running || session.removed || session.openState !== 'open'
    || session.pendingSubmissions.length > 0;

  async function checkTask() {
    if (previewBlocked || previewRequests.has(sessionId) || yamlImport.current || inFlight.current) return;
    let request;
    let prompt;
    try {
      request = { id: previewRequestId(), state: 'pending' };
      prompt = buildPreviewPrompt(form, request.id);
    } catch (failure) {
      setPreviewError(failure.message);
      return;
    }
    // Synchronous guard covers a second click before React renders.
    publishPreview(sessionId, request);
    setPreviewError('');
    try {
      await submitPrompt(sessionId, prompt, request.id);
      request.state = 'sent';
    } catch (failure) {
      if (failure?.submissionState === 'rejected') {
        request = null;
        if (mounted.current) setPreviewError(`检查尚未发送。${failure.message || ''}`);
      } else {
        request.state = 'unknown';
      }
    } finally {
      publishPreview(sessionId, request);
    }
  }

  function newPreview() {
    if (previewRequests.get(sessionId)?.state === 'pending') return;
    if (previewRequests.get(sessionId)?.state === 'unknown' && !previewRecovery) return;
    publishPreview(sessionId, null);
    setPreviewRecovery(false);
    setPreviewError('');
  }

  async function applyChanges(changes) {
    if (previewRequests.get(sessionId)?.state === 'pending' || inFlight.current || closeAttempt.current || queuedClosures(sessionId).size
      || ['ambiguous', 'handedOff'].includes(connectionHandoff.current)) return false;
    if (connectionFields.some(name => Object.hasOwn(changes, name))) {
      testAbort.current?.abort();
      if (connectionRef.current && !await closeReceipt(connectionRef.current)) return false;
      if (!mounted.current) return false;
      setConnectionState(null);
    }
    setForm(current => ({ ...current, ...changes }));
    setError('');
    setSent(false);
    sentOnce.current = false;
    return true;
  }

  function update(name, value) {
    if (yamlImport.current) return;
    return applyChanges(name === 'execution' ? { execution: value, repository: value === 'local' ? cwd : '' }
      : { [name]: value });
  }

  async function importYaml(file) {
    if (!file || previewRequests.get(sessionId)?.state === 'pending' || yamlImport.current || testing || inFlight.current || lockedConnection || session.running
      || closeAttempt.current || queuedClosures(sessionId).size
      || ['pending', 'ambiguous', 'handedOff'].includes(connectionHandoff.current)) return;
    setYamlMessage(null);
    if (file.size > yamlSizeLimit) {
      setYamlMessage({ error: true, text: 'YAML 文件不能超过 64 KiB。' });
      return;
    }
    yamlImport.current = true;
    setImporting(true);
    try {
      const source = await file.text().catch(() => { throw new Error('无法读取 YAML 文件。'); });
      if (!mounted.current) return;
      const task = readTaskYaml(source, cwd);
      const changes = Object.fromEntries(Object.entries(task).filter(([name, value]) => form[name] !== value));
      if (await applyChanges(changes) && mounted.current) {
        setYamlMessage({ text: '已导入 YAML。请核对三个栏目，再启动迭代。' });
      }
    } catch (failure) {
      if (mounted.current) setYamlMessage({ error: true, text: failure.message });
    } finally {
      yamlImport.current = false;
      if (mounted.current) setImporting(false);
    }
  }

  async function copyYamlTemplate() {
    try {
      await navigator.clipboard.writeText(taskYamlTemplate);
      if (mounted.current) setYamlMessage({ text: 'YAML 模板已复制，可交给 Agent 填写。' });
    } catch {
      if (mounted.current) setYamlMessage({ text: '请选中下方模板并手动复制。' });
    }
  }

  async function start(event) {
    event.preventDefault();
    if (blocked || previewRequests.get(sessionId)?.state === 'pending' || yamlImport.current || inFlight.current || sentOnce.current || closeAttempt.current || queuedClosures(sessionId).size
      || ['ambiguous', 'handedOff'].includes(connectionHandoff.current)) return;
    let prompt;
    try {
      prompt = buildPrompt(form, connection);
    } catch (failure) {
      setError(failure.message);
      return;
    }
    inFlight.current = true;
    setSending(true);
    setError('');
    const receipt = form.execution === 'remote' ? connectionRef.current : null;
    if (receipt) connectionHandoff.current = 'pending';
    try {
      await submitPrompt(sessionId, prompt);
      if (receipt && connectionRef.current === receipt) connectionHandoff.current = 'handedOff';
      sentOnce.current = true;
      if (mounted.current) setSent(true);
    } catch (failure) {
      const rejected = failure?.submissionState === 'rejected';
      if (receipt && connectionRef.current === receipt) {
        connectionHandoff.current = rejected ? 'owned' : 'ambiguous';
        if (rejected && !mounted.current) abandonConnection(receipt);
      }
      if (mounted.current) {
        setUncertain(Boolean(receipt) && !rejected);
        setError(rejected ? `任务尚未发送。${failure?.message || ''}`
          : '提交结果尚未确认。请先查看当前会话是否已收到任务，避免重复发送。');
      }
    } finally {
      inFlight.current = false;
      if (mounted.current) setSending(false);
    }
  }

  async function testConnection(fingerprint) {
    if (previewRequests.get(sessionId)?.state === 'pending' || testing || sending || yamlImport.current || inFlight.current || closeAttempt.current || queuedClosures(sessionId).size
      || connectionRef.current || session.running
      || ['ambiguous', 'handedOff'].includes(connectionHandoff.current)) return;
    testAbort.current?.abort();
    const abort = new AbortController();
    testAbort.current = abort;
    setTesting(true);
    setConnection(null);
    setError('');
    try {
      const result = await remoteRequest({ action: 'test', sessionId, options: {
        host: form.host, port: form.sshPort, user: form.sshUser,
        authType: form.authType, privateKey: form.privateKey, password: form.password,
        passphrase: form.passphrase, fingerprint: fingerprint || form.sshFingerprint,
        repository: form.repository, benchmark: form.benchmark, quality: form.quality,
      } }, abort.signal);
      if (!mounted.current || abort.signal.aborted) {
        if (result.connectionId) await closeReceipt(result);
        return;
      }
      setConnectionState(result);
      if (result.status === 'connected') {
        connectionRef.current = result;
        setConnection(result);
        setForm(value => ({ ...value, privateKey: '', password: '', passphrase: '',
          sshFingerprint: result.fingerprint }));
        if (keyInput.current) keyInput.current.value = '';
      }
    } catch (failure) {
      if (mounted.current && !abort.signal.aborted) setError(failure.message);
    } finally {
      if (mounted.current && testAbort.current === abort) setTesting(false);
    }
  }

  async function disconnectHandoff() {
    if (testing || closeAttempt.current?.pending) return;
    const queued = [...queuedClosures(sessionId)];
    if (queued.length) {
      for (const connectionId of queued) {
        const receipt = connectionRef.current?.connectionId === connectionId
          ? connectionRef.current : { connectionId };
        if (!await closeReceipt(receipt)) return;
      }
    } else if (connectionRef.current && ['ambiguous', 'handedOff'].includes(connectionHandoff.current)) {
      await closeReceipt(connectionRef.current);
    } else if (!connectionRef.current) {
      // A prior instance may have confirmed a pending close after this one mounted.
      setCloseState('idle');
    }
  }

  function canForget(connectionId) {
    return !closeAttempt.current?.pending && queuedClosures(sessionId).has(connectionId)
      && !closingReceipts.get(sessionId)?.get(connectionId)?.pending
      && unknownClosures.get(sessionId)?.has(connectionId);
  }

  function selectForget(connectionId) {
    if (!canForget(connectionId)) return;
    forgetSelection.current = { connectionId, token: unknownClosures.get(sessionId).get(connectionId) };
    setForgetId(connectionId);
  }

  function forgetReceipt(connectionId) {
    if (forgetSelection.current?.connectionId !== connectionId) return;
    if (!canForget(connectionId) || forgetSelection.current.token !== unknownClosures.get(sessionId)?.get(connectionId)) {
      forgetSelection.current = null;
      setForgetId(null);
      return;
    }
    removeReceipt(pendingClosures, sessionId, connectionId);
    removeReceipt(unknownClosures, sessionId, connectionId);
    if (connectionRef.current?.connectionId === connectionId) {
      connectionRef.current = null;
      connectionHandoff.current = 'owned';
      sentOnce.current = false;
      setConnection(null);
      setConnectionState(null);
      setUncertain(false);
      setSent(false);
    }
    if (closeAttempt.current?.connectionId === connectionId) closeAttempt.current = null;
    forgetSelection.current = null;
    setForgetId(null);
    setCloseState(queuedClosures(sessionId).size ? 'failed' : 'idle');
    setError('已仅移除所选本地连接记录，未确认远程连接或任务停止。请自行检查远程机器并清理可能仍在运行的任务，再重新连接。');
  }

  function field(name, label, { options, multiline = false, wide = false, ...attributes } = {}) {
    const props = {
      name, value: form[name], disabled: previewPending || sending || testing || importing || lockedConnection || (form.execution === 'remote' && session.running),
      onChange: event => update(name, event.target.value), ...attributes,
    };
    let input;
    if (options) {
      input = h('select', props, options.map(([value, title]) => h('option', { key: value, value }, title)));
    } else {
      input = h(multiline ? 'textarea' : 'input', props);
    }
    return h('label', { className: `irsi-field${wide ? ' irsi-wide' : ''}` }, h('span', null, label), input);
  }

  let preview;
  try {
    preview = buildPrompt(form, connection);
  } catch {
    preview = '填写必填项后，这里显示即将发送到当前 Agent 的完整 prompt。';
  }

  return h(React.Fragment, null,
    h('style', null, styles),
    h('button', { type: 'button', className: 'irsi-open', onClick: () => setOpen(true) }, 'InferRSI'),
    h('dialog', {
      ref: dialog, className: 'irsi-dialog', 'aria-labelledby': `irsi-title-${sessionId}`,
      onCancel: () => { testAbort.current?.abort(); setOpen(false); },
      onClose: () => { testAbort.current?.abort(); setOpen(false); },
    },
    h('header', null,
      h('div', null, h('h2', { id: `irsi-title-${sessionId}` }, '启动迭代优化'),
        h('p', null, '填写任务参数，交给当前 Agent 执行。进度与历史在 dashboard 查看。')),
      h('button', { type: 'button', 'aria-label': '关闭 InferRSI 表单', onClick: () => setOpen(false) }, '关闭')),
    h('form', { onSubmit: start },
      h('div', { className: 'irsi-yaml' },
        h('label', { className: 'irsi-field' },
          h('span', null, importing ? '正在导入 YAML…' : '导入 YAML'),
          h('input', { name: 'taskYaml', type: 'file', accept: '.yaml,.yml',
            disabled: previewPending || importing || sending || testing || lockedConnection || session.running,
            onChange: event => {
              const file = event.target.files?.[0];
              event.target.value = '';
              return importYaml(file);
            } })),
        h('p', null, '导入会替换三个栏目的任务字段。SSH 连接信息在表单中单独填写。'),
        h('details', null, h('summary', null, '给 Agent 的 YAML 模板'),
          h('pre', { className: 'irsi-preview' }, taskYamlTemplate),
          h('button', { type: 'button', onClick: copyYamlTemplate }, '复制 YAML 模板')),
        yamlMessage && h('div', { className: `irsi-message${yamlMessage.error ? ' irsi-error' : ''}`,
          role: yamlMessage.error ? 'alert' : 'status' }, yamlMessage.text)),
      h('fieldset', { className: 'irsi-section' },
        h('legend', null, '优化对象'),
        h('div', { className: 'irsi-fields' },
          field('repository', '目标仓库 *', { required: true, wide: true, maxLength: 1024,
            placeholder: form.execution === 'remote' ? '远程机器上的绝对仓库路径' : '本机仓库路径' }),
          field('model', '模型 *', { required: true, maxLength: 256, placeholder: '模型名称或已有权重路径' }),
          field('framework', '推理框架', { options: [['auto', '从仓库识别'], ['vllm', 'vLLM'], ['vllm-omni', 'vLLM-Omni'], ['sglang', 'SGLang'], ['pytorch', 'PyTorch'], ['other', '其他']] }),
          field('plane', '本轮改动范围 *', { required: true, wide: true, options: [['', '请选择'], ['harness', 'Harness / 执行与评测'], ['model', 'Model / 模型与算子'], ['infra', 'Infra / 基础设施']] }),
          field('objective', '优化目标 *', { required: true, multiline: true, wide: true, maxLength: 4096, placeholder: '希望改善什么，面向什么模型和工作负载' }))),
      h('fieldset', { className: 'irsi-section' },
        h('legend', null, '测试环境'),
        h('div', { className: 'irsi-fields' },
          field('backend', '硬件后端 *', { required: true, options: [['', '请选择'], ['gpu', 'GPU'], ['npu', 'NPU'], ['musa', 'MUSA']] }),
          field('execution', '运行位置', { options: [['local', '本机运行'], ['remote', '远程机器']] }),
          field('device', '设备与运行环境', { wide: true, maxLength: 1024, placeholder: '设备型号、卡数或已准备好的环境' }),
          field('benchmark', '已有基准脚本', { maxLength: 1024, placeholder: '仓库中的脚本路径' }),
          field('quality', '已有质量验证脚本', { maxLength: 1024, placeholder: '仓库中的验证脚本路径' }),
          field('campaign', 'Campaign 目录', { wide: true, maxLength: 1024, placeholder: '现有 campaign 路径，留空由 Agent 准备' }),
          field('maxRounds', '最多优化轮数 *', { type: 'number', required: true, min: 1, step: 1, placeholder: '填写轮数上限' }),
          field('maxMinutes', '总时间预算（分钟）*', { type: 'number', required: true, min: 1, step: 1, placeholder: '填写总时间上限' }),
          form.execution === 'remote' && h('fieldset', { className: 'irsi-wide irsi-remote' },
            h('legend', null, 'SSH 远程连接'),
            h('div', { className: 'irsi-fields' },
              field('host', '机器 IP *', { required: true, placeholder: '目标机器的 IPv4 或 IPv6', maxLength: 64 }),
              field('sshPort', 'SSH 端口 *', { required: true, type: 'number', min: 1, max: 65535, step: 1 }),
              field('sshUser', 'SSH 用户名 *', { required: true, maxLength: 128 }),
              field('authType', '认证方式', { options: [['key', 'SSH 私钥'], ['password', '用户密码']] }),
              form.authType === 'key' && h('label', { className: 'irsi-field irsi-wide' },
                h('span', null, form.privateKey ? 'SSH 私钥已载入' : '选择 SSH 私钥文件'),
                h('input', { ref: keyInput, type: 'file', disabled: testing || sending || importing || lockedConnection || session.running,
                  onChange: async event => {
                    const file = event.target.files?.[0];
                    if (!file) return;
                    if (file.size > 64 * 1024) { setError('私钥文件超过大小限制。'); return; }
                    update('privateKey', await file.text());
                  } })),
              form.authType === 'key'
                ? field('passphrase', '私钥口令（如有）', { type: 'password', autoComplete: 'new-password', maxLength: 4096 })
                : field('password', 'SSH 用户密码', { type: 'password', autoComplete: 'new-password', maxLength: 4096 }),
              field('sshFingerprint', '服务器指纹（首次连接可留空）', { wide: true, placeholder: 'SHA256:…', maxLength: 128 })),
            h('p', null, '连接到远程 Linux 主机。请在「优化对象」填写远程仓库的绝对路径。'),
            h('button', { type: 'button', disabled: testing || sending || importing || lockedConnection || session.running || Boolean(connection),
              onClick: () => testConnection() }, testing ? '正在测试…' : connection ? '连接已验证' : '测试连接'),
            connectionState?.status === 'verify_host' && h('div', { className: 'irsi-message' },
              h('p', null, '请核对服务器指纹'), h('code', { className: 'irsi-fingerprint' }, connectionState.fingerprint),
              h('button', { type: 'button', disabled: testing || importing, onClick: () => testConnection(connectionState.fingerprint) }, '信任此指纹并测试')),
            connection && h('div', { className: 'irsi-message', role: 'status' }, 'SSH 认证与仓库访问成功。本会话可使用该远程连接。')))),
      h('fieldset', { className: 'irsi-section' },
        h('legend', null, '验收标准'),
        h('p', null, '填写已确定的标准。缺失项由 Agent 在实验前核对。'),
        h('div', { className: 'irsi-fields' },
          field('constraints', '验收指标、门槛与约束', { multiline: true, wide: true, maxLength: 4096, placeholder: '填写性能指标、目标值、质量门槛和其他限制' }),
          field('acceptance', '验收 Issue 或已有计划', { maxLength: 2048, placeholder: '已有验收记录的链接或路径' }),
          field('baseline', '基线修订', { maxLength: 256, placeholder: '已接受的 baseline revision' }))),
      h('details', null, h('summary', null, '查看生成的 prompt'), h('pre', { className: 'irsi-preview' }, preview)),
      error && h('div', { className: 'irsi-message irsi-error', role: 'alert' }, error),
      lockedConnection && h('div', { className: 'irsi-message', role: 'status' },
        h('p', null, !protectedConnection ? '仍有待确认断开的旧远程连接。请重试断开，确认后再填写任务、测试连接或切换到本机。'
          : uncertain ? '远程连接已保留，任务可能已开始。离开表单不会断开连接；连接保留到会话结束。请查看会话后决定，断开连接可能中止正在执行的任务。'
            : '远程连接已交给当前会话使用。离开表单不会断开连接；连接保留到会话结束。如需重新填写任务，请先明确断开连接；这可能中止已发送的任务。'),
        h('button', { type: 'button', disabled: testing, onClick: () => setOpen(false) }, '保留连接，查看会话'),
        h('button', { type: 'button', disabled: testing || closeState === 'closing', onClick: disconnectHandoff }, closeState === 'closing' ? '正在断开…'
          : protectedConnection ? '断开远程连接（可能中止任务）' : '重试断开远程连接')),
      [...queuedClosures(sessionId)].filter(canForget)
        .map(connectionId => h('div', { key: connectionId, className: 'irsi-message', 'data-connection-id': connectionId },
          h('p', null, '宿主已找不到这条连接记录；这不代表远程连接或任务已经停止。'),
          h('code', { className: 'irsi-fingerprint' }, connectionId),
          forgetId === connectionId && forgetSelection.current?.token === unknownClosures.get(sessionId)?.get(connectionId) ? h(React.Fragment, null,
            h('p', null, '确认仅放弃这条本地记录？这不会关闭远程连接，也无法确认远程任务停止。你需要自行核验并清理远程任务。'),
            h('button', { type: 'button', disabled: closeState === 'closing', onClick: () => forgetReceipt(connectionId) }, '确认放弃本地记录'),
            h('button', { type: 'button', onClick: () => { forgetSelection.current = null; setForgetId(null); } }, '取消'))
            : h('button', { type: 'button', disabled: closeState === 'closing', onClick: () => selectForget(connectionId) }, '放弃此本地连接记录'))),
      sent && h('div', { className: 'irsi-message', role: 'status' }, '任务已发送到当前 Agent。关闭表单后可在会话中查看执行进展。'),
      h('div', { className: 'irsi-message', role: 'status', 'data-preview-state': previewRequest?.state || 'idle' },
        form.execution === 'remote' ? h('p', null, '远端允许列表尚不支持 task.preview；本机检查已禁用，不会连接 SSH 或切换执行位置。')
          : h('p', null, '检查允许缺项，只返回预览，不启动实验。GPU/NPU、设备和脚本路径仅作提示；实际 backend、完整命令和测量重复次数需在标准任务文件中填写。'),
        previewRequest && h('code', null, previewRequest.id),
        previewRequest?.state === 'pending' && h('p', null, '正在发送检查请求…'),
        previewRequest?.state === 'sent' && h('p', null, '检查请求已发送；预览结果请查看原会话。这不代表任务已启动。'),
        previewRequest?.state === 'unknown' && h('p', null, '送达未知。请先按上方 request_id 查看原会话及工具回执；同一次检查不会自动重发。'),
        !previewRequest && h('p', null, '刷新后若此前检查的回执不明，状态仍是送达未知。先查看原会话中的 request_id 和工具结果；点击检查任务将明确发起一次新检查。草案不会保存在页面中。'),
        previewRequest && h('button', { type: 'button', onClick: () => { setPreviewRecovery(true); setOpen(false); } }, '查看原会话'),
        previewRequest?.state === 'sent' && h('button', { type: 'button', onClick: newPreview }, '新建检查'),
        previewRequest?.state === 'unknown' && previewRecovery && h('button', { type: 'button', onClick: newPreview }, '已核对历史，仍要新建检查')),
      previewError && h('div', { className: 'irsi-message irsi-error', role: 'alert' }, previewError),
      h('div', { className: 'irsi-actions' },
        h('span', null, session.running ? '当前 Agent 正在工作，请待本次任务结束后启动。' : '提交到当前会话 · 受填写的轮数与时间预算约束'),
        h('button', { type: 'button', disabled: previewBlocked, onClick: checkTask }, '检查任务'),
        h('button', { type: 'submit', className: 'irsi-start', disabled: blocked }, sending ? '正在发送…' : sent ? '已发送' : '启动迭代')))));
}

function FormAction(props) {
  return h(IterationForm, { ...props, key: props.sessionId });
}

function apply(ctx) {
  ctx.slots.inject('conversation.input.right', () => ctx.slots.register({
    name: 'conversation.input.right', id: 'inferrsi-form', order: 40,
    inject: () => ({
      remoteRequest: async (payload, signal) => {
        if (payload.action === 'test' && !globalThis.isSecureContext) {
          throw new Error('输入 SSH 凭据需要使用本机 DSH 页面或 HTTPS 连接。');
        }
        const response = await fetch(new URL('api/inferrsi/connection', document.baseURI), {
          method: 'POST', credentials: 'same-origin', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload), signal,
        });
        const result = await response.json();
        if (!response.ok || result.status === 'error') {
          const error = new Error(result.message || '连接请求未完成，请检查网络后重试。');
          if (payload.action === 'close' && response.status === 400 && result.status === 'error'
            && typeof result.code === 'string') error.code = result.code;
          throw error;
        }
        return result;
      },
      submitPrompt: async (sessionId, text, previewId) => {
        let attempted = false;
        try {
          const scope = ctx.sessions.scope(sessionId);
          if (!scope) throw new Error('当前会话已关闭，请重新打开后提交。');
          const session = ctx.sessions.sessionOf(scope);
          if (!session || session.getSnapshot().running) throw new Error('当前 Agent 正忙，请稍后再试。');
          if (previewId) {
            if (typeof session.prompt !== 'function') throw new Error('当前宿主不支持检查请求，请更新 DSH。');
            attempted = true;
            // Use the public Session API: conversation.send discards the structured
            // admission result. Await this exact request, never a shared promptError.
            const result = await session.prompt([{ type: 'text', text }], 'queue', undefined, previewId);
            if (result?.ok === true && result.value?.accepted === true) return;
            const failure = result?.error;
            const refused = result?.ok === false && (
              (failure?.code === 'session/not-found' && failure.details?.sessionId === sessionId)
              || (failure?.code === 'remote-access/denied' && failure.details?.action === 'session/prompt')
              || failure?.code === 'session/model-unavailable'
              || failure?.code === 'session/attachment-invalid');
            // gateway/internal also represents lost transport receipts. Unknown
            // codes and malformed acknowledgements cannot prove non-admission.
            if (refused) attempted = false;
            throw new Error(failure?.message || '检查请求的送达回执不明。');
          }
          const conversation = scope.get('conversation');
          if (!conversation) throw new Error('当前会话的消息服务不可用。');
          attempted = true;
          await conversation.send(text);
        } catch (failure) {
          const error = new Error(failure?.message || '提交未完成。');
          error.submissionState = attempted ? 'ambiguous' : 'rejected';
          throw error;
        }
      },
    }),
  }, FormAction));
}

module.exports = { inject: ['slots', 'sessions', 'conversation'], apply };
