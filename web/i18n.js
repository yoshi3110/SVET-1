// UI strings. To add a language, copy one block (e.g. `en`), translate the
// values and add its code to LANGS. Russian labels on the panel are part of
// the machine's look and are intentionally not translated.
'use strict';

const LANGS = { ja: '日本語', en: 'English', zh: '简体中文' };

const I18N = {
  ja: {
    sub: '推論可視化計算機 ・ 操作卓', hide: '隠す', show: '操作卓', lang: '表示言語',
    h_model: 'モデル', h_input: '入力', mode_chat: '対話', mode_raw: '続きを書く',
    sys_summary: 'システムプロンプト（任意）', sys_ph: '例：あなたは詩人です。', sys_default: '空欄のときの既定: ',
    prompt_default: '光と音で計算する機械について、短い詩を書いてください。',
    maxTokens: '最大トークン数', seed: 'シード（0=毎回変える）', temp: '温度', topP: 'top_p', rep: '繰り返し抑制',
    start: '開始 ▶', stop: '停止 ■',
    h_speed: '速度', speed_gen: '生成', speed_read: 'プロンプト読込', speed_1: '1倍（1演算＝1サンプル）', speed_n: n => `${n}倍`,
    speed_info: (k, s, sr) => `1トークン ≒ ${k}千個の演算結果 → 約${s}秒（${sr}Hz で1個＝1サンプル）`,
    h_sound: '音', vol_master: '全体', vol_bit: 'ビット直結', bit_sel: '取り出すビット', vol_pcm: '波形直結', vol_chip: '4ch音源',
    bit_name: b => b === 15 ? `ビット15（符号）` : b >= 10 ? `ビット${b}（指数部）` : `ビット${b}（仮数部）`,
    h_light: '光', glow: '残光',
    h_rec: '記録', rec_start: '録画開始 ●', rec_stop: '録画停止 ■', fullscreen: '全画面', rec_info: '画面と音を WebM 形式で保存します（ブラウザのダウンロードフォルダへ）。',
    recording: '録画中…', rec_saved: mb => `保存しました（${mb} MB）`,
    h_out: '出力テキスト', keys: 'キー操作：F 全画面 ／ H 操作卓の表示切替 ／ Space 開始・停止',
    checking: '確認中…', loading: '読み込み中…', load_failed: e => '読み込み失敗: ' + e, no_model: 'モデルがありません。下から選んでダウンロードしてください。',
    downloading: (name, f, d, t) => `ダウンロード中: ${name}（${f} ${d} / ${t} MB）`, dl_error: e => 'ダウンロード失敗: ' + e + '（もう一度押すと続きから再開します）',
    server_down: 'サーバーに接続できません（黒いウィンドウが閉じられた可能性があります）', ui_error: e => '画面の処理でエラーが起きました: ' + e,
    model_line: st => `${st.model}（${st.layers}層・隠れ次元${st.hidden}・語彙${st.vocab}・${st.threads}スレッド）`,
    start_failed: e => '開始できませんでした: ' + e,
    rec_mark: '★ おすすめ', use: '使う', in_use: '使用中', download: 'ダウンロード', installed: 'ダウンロード済み',
    dl_note: 'モデルは Hugging Face から model フォルダへ保存されます。中断しても、もう一度押せば続きから再開します。',
    others: 'そのほかのモデル（手動で置いたもの）', good_at: '得意な言語', license: 'ライセンス',
    langNames: { ja: '日本語', en: '英語', zh: '中国語', ko: '韓国語', fr: 'フランス語', es: 'スペイン語', de: 'ドイツ語', ru: 'ロシア語', multi: 'ほか多言語' },
    // panel (canvas)
    c_header: '推論可視化計算機 ・ 言語モデルの演算を一つずつ光と音に変える',
    c_st: ['電源', '読込', '出力', '停止'], c_takt: '位置',
    c_layer: '層（どの層を計算中か）', c_ops: '演算の種類', c_addr: '出力の行番号（2進）', c_reg: 'いま出た演算結果（float16 のビット）',
    c_scope: '音の波形', c_mem: '演算の出力（1灯＝1値）', c_flow: '残差ストリーム（層ごとの状態）', c_attn: '注意（どの過去の語を見ているか）',
    c_cand: '次の語の候補（確率）', c_tape: '入出力テープ（上：トークン番号の穿孔 ／ 下：文字）', c_compress: n => `（${n}値→1灯）`,
    ops: ['埋め込み', '正規化(注意前)', 'クエリ射影', 'キー射影', 'バリュー射影', '注意スコア', '注意の重み付け和', '出力射影',
      '正規化(FFN前)', 'ゲート射影', 'アップ射影', '活性化 SiLU×', 'ダウン射影', '最終正規化', '語彙スコア'],
  },
  en: {
    sub: 'Inference visualizer · console', hide: 'Hide', show: 'Console', lang: 'Language',
    h_model: 'Model', h_input: 'Input', mode_chat: 'Chat', mode_raw: 'Continue text',
    sys_summary: 'System prompt (optional)', sys_ph: 'e.g. You are a poet.', sys_default: 'Default when empty: ',
    prompt_default: 'Write a short poem about a machine that computes with light and sound.',
    maxTokens: 'Max tokens', seed: 'Seed (0 = random)', temp: 'Temperature', topP: 'top_p', rep: 'Repetition penalty',
    start: 'Start ▶', stop: 'Stop ■',
    h_speed: 'Speed', speed_gen: 'Generation', speed_read: 'Prompt reading', speed_1: '1× (1 value = 1 sample)', speed_n: n => `${n}×`,
    speed_info: (k, s, sr) => `1 token ≈ ${k}k computed values → about ${s} s (1 value = 1 sample at ${sr} Hz)`,
    h_sound: 'Sound', vol_master: 'Master', vol_bit: 'Raw bit', bit_sel: 'Bit to play', vol_pcm: 'Raw wave', vol_chip: '4-ch chip',
    bit_name: b => b === 15 ? `bit 15 (sign)` : b >= 10 ? `bit ${b} (exponent)` : `bit ${b} (mantissa)`,
    h_light: 'Light', glow: 'Afterglow',
    h_rec: 'Record', rec_start: 'Record ●', rec_stop: 'Stop recording ■', fullscreen: 'Fullscreen', rec_info: 'Saves the panel and sound as WebM (to your browser\'s download folder).',
    recording: 'Recording…', rec_saved: mb => `Saved (${mb} MB)`,
    h_out: 'Output text', keys: 'Keys: F fullscreen / H toggle console / Space start-stop',
    checking: 'Checking…', loading: 'Loading…', load_failed: e => 'Failed to load: ' + e, no_model: 'No model yet. Pick one below and download it.',
    downloading: (name, f, d, t) => `Downloading ${name} (${f} ${d} / ${t} MB)`, dl_error: e => 'Download failed: ' + e + ' (press again to resume)',
    server_down: 'Cannot reach the server (the console window may have been closed)', ui_error: e => 'Page error: ' + e,
    model_line: st => `${st.model} (${st.layers} layers · hidden ${st.hidden} · vocab ${st.vocab} · ${st.threads} threads)`,
    start_failed: e => 'Could not start: ' + e,
    rec_mark: '★ Recommended', use: 'Use', in_use: 'In use', download: 'Download', installed: 'Downloaded',
    dl_note: 'Models are saved from Hugging Face into the model folder. If a download stops, press again to resume.',
    others: 'Other models (placed manually)', good_at: 'Languages', license: 'License',
    langNames: { ja: 'Japanese', en: 'English', zh: 'Chinese', ko: 'Korean', fr: 'French', es: 'Spanish', de: 'German', ru: 'Russian', multi: 'and more' },
    c_header: 'Inference visualizer · turns every operation of a language model into light and sound',
    c_st: ['POWER', 'READ', 'WRITE', 'HALT'], c_takt: 'position',
    c_layer: 'layer being computed', c_ops: 'operation', c_addr: 'output row (binary)', c_reg: 'latest result (float16 bits)',
    c_scope: 'sound wave', c_mem: 'operation output (1 lamp = 1 value)', c_flow: 'residual stream (state after each layer)', c_attn: 'attention (which past tokens it looks at)',
    c_cand: 'next-token candidates', c_tape: 'I/O tape (top: token id punched / bottom: text)', c_compress: n => `(${n} values → 1 lamp)`,
    ops: ['embedding', 'norm (pre-attn)', 'query proj.', 'key proj.', 'value proj.', 'attention scores', 'attention mix', 'output proj.',
      'norm (pre-FFN)', 'gate proj.', 'up proj.', 'SiLU × up', 'down proj.', 'final norm', 'vocabulary logits'],
  },
  zh: {
    sub: '推理可视化计算机 · 控制台', hide: '隐藏', show: '控制台', lang: '界面语言',
    h_model: '模型', h_input: '输入', mode_chat: '对话', mode_raw: '续写',
    sys_summary: '系统提示词（可选）', sys_ph: '例如：你是一位诗人。', sys_default: '留空时默认：',
    prompt_default: '请写一首关于用光和声音进行计算的机器的短诗。',
    maxTokens: '最大 token 数', seed: '随机种子（0=每次不同）', temp: '温度', topP: 'top_p', rep: '重复惩罚',
    start: '开始 ▶', stop: '停止 ■',
    h_speed: '速度', speed_gen: '生成', speed_read: '读取提示', speed_1: '1倍（1个运算=1个采样）', speed_n: n => `${n}倍`,
    speed_info: (k, s, sr) => `1 个 token ≈ ${k}千个运算结果 → 约 ${s} 秒（${sr}Hz 下 1 个=1 采样）`,
    h_sound: '声音', vol_master: '总音量', vol_bit: '比特直连', bit_sel: '取出的比特', vol_pcm: '波形直连', vol_chip: '4声道音源',
    bit_name: b => b === 15 ? `第15位（符号）` : b >= 10 ? `第${b}位（指数）` : `第${b}位（尾数）`,
    h_light: '光', glow: '余辉',
    h_rec: '录制', rec_start: '开始录制 ●', rec_stop: '停止录制 ■', fullscreen: '全屏', rec_info: '将画面和声音保存为 WebM（保存到浏览器的下载文件夹）。',
    recording: '录制中…', rec_saved: mb => `已保存（${mb} MB）`,
    h_out: '输出文本', keys: '按键：F 全屏 ／ H 显示或隐藏控制台 ／ 空格 开始・停止',
    checking: '检查中…', loading: '加载中…', load_failed: e => '加载失败：' + e, no_model: '还没有模型。请在下方选择并下载。',
    downloading: (name, f, d, t) => `正在下载 ${name}（${f} ${d} / ${t} MB）`, dl_error: e => '下载失败：' + e + '（再按一次可继续下载）',
    server_down: '无法连接服务器（黑色窗口可能已关闭）', ui_error: e => '页面出错：' + e,
    model_line: st => `${st.model}（${st.layers}层・隐藏维度${st.hidden}・词表${st.vocab}・${st.threads}线程）`,
    start_failed: e => '无法开始：' + e,
    rec_mark: '★ 推荐', use: '使用', in_use: '使用中', download: '下载', installed: '已下载',
    dl_note: '模型会从 Hugging Face 保存到 model 文件夹。下载中断后再按一次即可继续。',
    others: '其他模型（手动放入）', good_at: '擅长语言', license: '许可证',
    langNames: { ja: '日语', en: '英语', zh: '中文', ko: '韩语', fr: '法语', es: '西班牙语', de: '德语', ru: '俄语', multi: '及其他多种语言' },
    c_header: '推理可视化计算机 · 把语言模型的每一次运算变成光和声音',
    c_st: ['电源', '读取', '输出', '停机'], c_takt: '位置',
    c_layer: '正在计算的层', c_ops: '运算类型', c_addr: '输出行号（二进制）', c_reg: '刚得到的运算结果（float16 比特）',
    c_scope: '声音波形', c_mem: '运算输出（1灯=1个值）', c_flow: '残差流（每层之后的状态）', c_attn: '注意力（在看哪些之前的词）',
    c_cand: '下一个词的候选（概率）', c_tape: '输入输出纸带（上：token 编号穿孔 ／ 下：文字）', c_compress: n => `（${n}个值→1灯）`,
    ops: ['嵌入', '归一化(注意力前)', '查询投影', '键投影', '值投影', '注意力分数', '注意力加权和', '输出投影',
      '归一化(FFN前)', '门控投影', '上投影', 'SiLU×激活', '下投影', '最终归一化', '词表分数'],
  },
};

let LANG = 'en';
function T(key, ...args) {
  const v = (I18N[LANG] && I18N[LANG][key]) ?? I18N.en[key];
  return typeof v === 'function' ? v(...args) : v;
}
function pickLang() {
  try { const s = localStorage.getItem('svet.lang'); if (s && I18N[s]) return s; } catch (e) { }
  const nav = (navigator.languages || [navigator.language || 'en']).map(x => x.toLowerCase());
  for (const n of nav) { const p = n.split('-')[0]; if (I18N[p]) return p; }
  return 'en';
}
LANG = pickLang();
