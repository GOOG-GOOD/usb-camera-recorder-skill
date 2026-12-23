/* 摄像头录像控制台 —— 前端交互 */
(function () {
  'use strict';

  const $ = (id) => document.getElementById(id);
  let selectedVideo = null;
  let lastConfigKey = '';

  function toast(msg, ms) {
    const t = $('toast');
    t.textContent = msg;
    t.hidden = false;
    clearTimeout(toast._timer);
    toast._timer = setTimeout(() => { t.hidden = true; }, ms || 2600);
  }

  async function api(url, options) {
    const res = await fetch(url, options);
    if (!res.ok) throw new Error('HTTP ' + res.status);
    return await res.json();
  }

  function post(url, body) {
    return api(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: body ? JSON.stringify(body) : '{}'
    });
  }

  function setConfig(patch) {
    return post('/api/config', patch).catch(e => console.warn(e));
  }

  /* ---------- 今日有人时段 ---------- */
  async function refreshTimeline() {
    try {
      const t = await api('/api/timeline');
      const panel = $('timelinePanel');
      if (!panel) return;
      const box = $('timelineRanges');
      if (!t.ranges || !t.ranges.length) {
        panel.hidden = true;
        return;
      }
      panel.hidden = false;
      box.textContent = '';
      t.ranges.forEach((r) => {
        const chip = document.createElement('span');
        chip.className = 'timeline-chip';
        chip.textContent = r.start + ' ~ ' + r.end;
        box.appendChild(chip);
      });
      $('timelineTotal').textContent = t.total_minutes;
    } catch (e) { /* 忽略 */ }
  }

  /* ---------- 状态轮询 ---------- */
  async function refreshStatus() {
    try {
      const s = await api('/api/status');
      const badge = $('stateBadge');
      badge.classList.toggle('rec', !!s.recording);
      $('stateText').textContent = s.state_text;
      $('knownFaceCount').textContent = s.known_face_count;
      $('curFile').textContent = s.current_file;
      $('curDuration').textContent = s.segment_duration;
      $('segCount').textContent = s.segment_count + ' 个';
      $('usedMb').textContent = s.used_mb + ' MB';
      $('freeGb').textContent = (s.free_gb || '—') + ' GB';
      $('humanState').textContent = s.human_detected ? '检测到人' : '未检测到';
      $('humanState').className = s.human_detected ? 'hot' : '';
      $('faceDetail').textContent = s.face_count + ' 人';
      $('faceDeleted').textContent = s.deleted_face_count;
      $('faceCountShow').textContent = s.face_count + ' 人';
      $('capturedShow').textContent = s.captured_face_count + ' 张';
      $('enrolledShow').textContent = s.auto_enrolled_count + ' 人';
      const chip = $('detectChip');
      chip.textContent = s.human_detected ? ('检测到人 (' + s.people_count + ')') : '未检测到人';
      chip.className = 'detect-chip' + (s.human_detected ? ' hot' : '');
      let rec = '—';
      if (s.known_count > 0 && s.stranger_count > 0) rec = '家人 + 陌生人';
      else if (s.known_count > 0) rec = '家人：' + (s.known_names.join('、') || '已知');
      else if (s.stranger_count > 0) rec = '陌生人';
      $('recognizeShow').textContent = rec;
      $('minPeopleShow').textContent = s.config.min_people + ' 人';

      // 表单状态（避免用户操作时被覆盖）
      const optDetect = $('optDetect'), optFace = $('optFaceFilter');
      const optQuick = $('optDetectQuick'), optCapture = $('optCaptureFace'), optEnroll = $('optAutoEnroll');
      if (document.activeElement !== optDetect) optDetect.checked = !!s.config.detect_human;
      if (document.activeElement !== optQuick) optQuick.checked = !!s.config.detect_human;
      if (document.activeElement !== optFace) optFace.checked = !!s.config.face_filter;
      if (document.activeElement !== optCapture) optCapture.checked = !!s.config.capture_faces_during_record;
      if (document.activeElement !== optEnroll) optEnroll.checked = !!s.config.auto_enroll_captured;
      $('optSensitivity').value = s.config.sensitivity;
      $('optMinPeople').value = String(s.config.min_people);

      $('btnStart').disabled = !!s.recording;
      $('btnStop').disabled = !s.recording;
      const liveTag = $('liveTag');
      liveTag.textContent = s.recording ? '● 录像中' : '● 预览中';
      liveTag.style.color = s.recording ? '#f5222d' : '#2eb45c';

      const err = $('errBox');
      if (s.detector_error) { err.hidden = false; err.textContent = s.detector_error; }
      else err.hidden = true;

      // 摄像头正常时隐藏提示层，异常时才显示
      const overlay = $('videoOverlay');
      overlay.hidden = !!s.camera_ok;
      overlay.textContent = s.detector_error || '摄像头未就绪';
    } catch (e) {
      console.warn('status error', e);
    }
  }

  /* ---------- 录像列表 ---------- */
  async function refreshRecordings() {
    try {
      const list = await api('/api/recordings');
      const body = $('recordBody');
      body.innerHTML = '';
      if (!list.length) {
        body.innerHTML = '<tr class="empty"><td colspan="5">暂无录像，点击“录像开始”后自动生成</td></tr>';
        return;
      }
      list.forEach(item => {
        const tr = document.createElement('tr');
        tr.dataset.name = item.name;
        if (item.name === selectedVideo) tr.classList.add('selected');
        tr.innerHTML =
          '<td>' + item.time + '</td>' +
          '<td>' + item.name + '</td>' +
          '<td>' + item.size_mb + ' MB</td>' +
          '<td>' + item.duration + '</td>' +
          '<td><button class="row-btn">预览</button></td>';
        tr.addEventListener('click', () => {
          selectedVideo = item.name;
          document.querySelectorAll('#recordBody tr').forEach(r => r.classList.remove('selected'));
          tr.classList.add('selected');
        });
        tr.addEventListener('dblclick', () => openVideo(item.name));
        tr.querySelector('.row-btn').addEventListener('click', (e) => {
          e.stopPropagation(); openVideo(item.name);
        });
        body.appendChild(tr);
      });
    } catch (e) { console.warn(e); }
  }

  function openVideo(name) {
    $('videoTitle').textContent = '录像预览 - ' + name;
    const player = $('player');
    player.src = '/api/recordings/' + encodeURIComponent(name);
    player.load();
    player.play().catch(() => {});
    $('videoModal').hidden = false;
    selectedVideo = name;
  }

  function closeVideo() {
    const player = $('player');
    player.pause();
    player.removeAttribute('src');
    player.load();
    $('videoModal').hidden = true;
  }

  /* ---------- 人脸识别库管理 ---------- */
  let currentFaceName = '';

  async function refreshFaces() {
    try {
      const data = await api('/api/faces');
      const box = $('faceList');
      box.innerHTML = '';
      if (!data.faces.length) {
        box.innerHTML = '<p class="muted">暂无已登记人员</p>';
        return;
      }
      data.faces.forEach(f => {
        const card = document.createElement('div');
        card.className = 'face-card';
        card.innerHTML =
          (f.thumb ? '<img loading="lazy" src="' + f.thumb + '" alt="' + f.name + '">'
                   : '<div style="height:120px;background:#f2f4f7"></div>') +
          '<div class="face-meta"><b>' + f.name + '</b><span>' + f.samples + ' 个样本</span></div>' +
          '<div class="face-actions">' +
          '<button class="btn btn-mini face-rename">重命名</button>' +
          '<button class="btn btn-mini btn-danger face-delete">删除</button>' +
          '</div>';
        card.addEventListener('click', () => showFaceDetail(f.name));
        card.querySelector('.face-rename').addEventListener('click', e => {
          e.stopPropagation(); renameFace(f.name);
        });
        card.querySelector('.face-delete').addEventListener('click', e => {
          e.stopPropagation(); deleteFace(f.name);
        });
        box.appendChild(card);
      });
    } catch (e) { console.warn(e); }
  }

  async function showFaceDetail(name) {
    currentFaceName = name;
    $('faceDetail').hidden = false;
    $('faceDetailName').textContent = name + '（样本管理）';
    try {
      const list = await api('/api/faces/samples?name=' + encodeURIComponent(name));
      const box = $('faceSamples');
      box.innerHTML = '';
      if (!list.length) {
        box.innerHTML = '<p class="muted">该档案暂无样本</p>';
        return;
      }
      list.forEach(s => {
        const div = document.createElement('div');
        div.className = 'capture-item sample-item';
        div.innerHTML = '<img loading="lazy" src="' + s.url + '" alt="样本">' +
          '<button class="sample-del" title="删除该样本">删除</button>';
        div.querySelector('.sample-del').addEventListener('click', () => {
          if (!confirm('删除该样本？')) return;
          post('/api/faces/sample/delete', { name: name, file: s.file }).then(r => {
            toast(r.msg); showFaceDetail(name); refreshFaces(); refreshStatus();
          }).catch(() => toast('删除失败'));
        });
        box.appendChild(div);
      });
    } catch (e) { console.warn(e); }
  }

  function renameFace(oldName) {
    const next = prompt('将「' + oldName + '」重命名为：', oldName);
    if (!next || !next.trim() || next.trim() === oldName) return;
    post('/api/faces/rename', { old: oldName, new: next.trim() }).then(r => {
      toast(r.msg);
      if (r.ok) { refreshFaces(); refreshCaptured(); refreshStatus(); }
    }).catch(() => toast('重命名失败'));
  }

  async function addFace(name) {
    if (!name || !name.trim()) { toast('请输入姓名'); return; }
    try {
      const r = await post('/api/faces/add', { name: name.trim() });
      toast(r.msg);
      if (r.ok) { $('faceName').value = ''; refreshFaces(); refreshStatus(); }
    } catch (e) { toast('添加失败'); }
  }

  function deleteFace(name) {
    if (!confirm('确定删除人脸「' + name + '」？')) return;
    post('/api/faces/delete', { name: name }).then(r => {
      toast(r.msg); refreshFaces(); refreshStatus();
    }).catch(() => toast('删除失败'));
  }

  /* ---------- 录像中抓拍的人脸信息 ---------- */
  async function refreshCaptured() {
    try {
      const list = await api('/api/faces/captured');
      const box = $('captureList');
      box.innerHTML = '';
      if (!list.length) {
        box.innerHTML = '<p class="muted">暂无抓拍记录。开始录像并有人出现时会自动保存。</p>';
        return;
      }
      list.forEach(item => {
        const div = document.createElement('div');
        div.className = 'capture-item';
        const enrolled = item.enrolled
          ? '<span class="enrolled-tag">已入库 · ' + item.enrolled + '</span>'
          : '<button class="enroll-btn" data-file="' + item.file + '">入库</button>';
        div.innerHTML =
          '<img loading="lazy" src="' + item.url + '" alt="' + item.label + '">' +
          '<div class="cap-info"><b>' + item.label + '</b>' + enrolled + '<br>' + item.time + '</div>';
        const btn = div.querySelector('.enroll-btn');
        if (btn) btn.addEventListener('click', () => enrollCaptured(btn.dataset.file));
        box.appendChild(div);
      });
    } catch (e) { console.warn(e); }
  }

  async function captureNow() {
    try {
      const r = await post('/api/faces/capture');
      toast(r.msg);
      if (r.ok) { refreshCaptured(); refreshStatus(); }
    } catch (e) { toast('抓拍失败'); }
  }

  async function enrollCaptured(file) {
    const name = prompt('输入入库姓名（已有姓名则并入该档案）：', '家人');
    if (!name || !name.trim()) return;
    try {
      const r = await post('/api/faces/enroll', { file: file, name: name.trim() });
      toast(r.msg);
      if (r.ok) { refreshCaptured(); refreshFaces(); refreshStatus(); }
    } catch (e) { toast('入库失败'); }
  }

  /* ---------- 弹窗 ---------- */
  function openModal(id) { $(id).hidden = false; }
  function closeModal(id) {
    $(id).hidden = true;
    if (id === 'videoModal') closeVideo();
  }
  document.querySelectorAll('[data-close]').forEach(btn => {
    btn.addEventListener('click', () => closeModal(btn.dataset.close));
  });
  document.querySelectorAll('.modal').forEach(m => {
    m.addEventListener('click', (e) => { if (e.target === m) closeModal(m.id); });
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') document.querySelectorAll('.modal').forEach(m => closeModal(m.id));
  });

  /* ---------- 按钮绑定 ---------- */
  $('btnStart').addEventListener('click', async () => {
    try { const r = await post('/api/start'); toast(r.msg); refreshStatus(); refreshRecordings(); }
    catch (e) { toast('开始失败'); }
  });
  $('btnStop').addEventListener('click', async () => {
    try { const r = await post('/api/stop'); toast(r.msg); refreshStatus(); setTimeout(refreshRecordings, 300); }
    catch (e) { toast('停止失败'); }
  });
  $('btnView').addEventListener('click', () => {
    refreshRecordings();
    $('listCard').scrollIntoView({ behavior: 'smooth', block: 'start' });
    toast('已刷新录像列表');
  });
  $('btnSnapshot').addEventListener('click', () => window.open('/api/snapshot', '_blank'));

  function syncHumanToggle(checked) {
    $('optDetect').checked = checked;
    $('optDetectQuick').checked = checked;
    setConfig({ detect_human: checked });
  }
  $('optDetect').addEventListener('change', e => syncHumanToggle(e.target.checked));
  $('optDetectQuick').addEventListener('change', e => syncHumanToggle(e.target.checked));
  $('optCaptureFace').addEventListener('change', e => setConfig({ capture_faces_during_record: e.target.checked }));
  $('optAutoEnroll').addEventListener('change', e => setConfig({ auto_enroll_captured: e.target.checked }));
  $('btnCaptureFace').addEventListener('click', captureNow);
  $('btnCapturedFaces').addEventListener('click', () => { refreshCaptured(); openModal('captureModal'); });
  $('btnRefreshCaptured').addEventListener('click', refreshCaptured);
  $('btnEnrollAll').addEventListener('click', async () => {
    try {
      const r = await post('/api/faces/enroll-all');
      toast(r.msg);
      refreshCaptured(); refreshFaces(); refreshStatus();
    } catch (e) { toast('批量入库失败'); }
  });
  $('optFaceFilter').addEventListener('change', e => setConfig({ face_filter: e.target.checked }));
  $('optSensitivity').addEventListener('change', e => setConfig({ sensitivity: e.target.value }));
  $('optMinPeople').addEventListener('change', e => setConfig({ min_people: parseInt(e.target.value, 10) }));

  function openFaceModal() {
    $('faceDetail').hidden = true;
    refreshFaces();
    openModal('faceModal');
  }
  $('btnFaceManage').addEventListener('click', (e) => { e.preventDefault(); openFaceModal(); });
  $('btnRefreshFaces').addEventListener('click', refreshFaces);
  $('btnCloseFaceDetail').addEventListener('click', () => { $('faceDetail').hidden = true; });
  $('btnAddFace').addEventListener('click', () => { openFaceModal(); setTimeout(() => $('faceName').focus(), 100); });
  $('btnModalAddFace').addEventListener('click', () => addFace($('faceName').value));
  $('faceName').addEventListener('keydown', e => { if (e.key === 'Enter') addFace($('faceName').value); });
  $('btnDeleteFace').addEventListener('click', openFaceModal);

  $('btnPhone').addEventListener('click', () => {
    const img = $('qrImg');
    const data = encodeURIComponent(window.location.href.split('#')[0]);
    img.src = 'https://api.qrserver.com/v1/create-qr-code/?size=220x220&data=' + data;
    img.onerror = () => { img.style.display = 'none'; };
    openModal('phoneModal');
  });

  async function openDir(which) {
    try {
      const r = await post('/api/open-dir', { which: which || 'recordings' });
      toast(r.msg);
    } catch (e) { toast('打开目录失败，请手动进入程序目录下的 recordings 文件夹'); }
  }
  $('btnOpenDir').addEventListener('click', () => openDir('recordings'));
  $('btnOpenCaptures').addEventListener('click', () => openDir('captures'));

  $('btnDeleteVideo').addEventListener('click', async () => {
    if (!selectedVideo) { toast('请先选中一条录像'); return; }
    if (!confirm('确定删除录像「' + selectedVideo + '」？')) return;
    try {
      await post('/api/recordings/' + encodeURIComponent(selectedVideo) + '/delete');
      selectedVideo = null;
      toast('已删除'); refreshRecordings(); refreshStatus();
    } catch (e) { toast('删除失败'); }
  });
  $('btnModalDelete').addEventListener('click', async () => {
    if (!selectedVideo) return;
    if (!confirm('确定删除该录像？')) return;
    try {
      await post('/api/recordings/' + encodeURIComponent(selectedVideo) + '/delete');
      closeVideo(); selectedVideo = null;
      toast('已删除'); refreshRecordings(); refreshStatus();
    } catch (e) { toast('删除失败'); }
  });

  /* ---------- 定时刷新 ---------- */
  refreshStatus();
  refreshRecordings();
  refreshTimeline();
  setInterval(refreshStatus, 1000);
  setInterval(refreshRecordings, 4000);
  setInterval(refreshTimeline, 60000);
})();
