/* People Analytics — Dashboard web responsivo (réplica nativa del proyecto Power BI PBIP) */
(function () {
  'use strict';

  const C = {
    petrol: '#1D5B6E',
    orange: '#D96B27',
    teal: '#1D7A74',
    crimson: '#8B2635',
    slate: '#5A625E',
    ochre: '#C9A227',
    text: '#1C2321',
    grid: '#ECE7DF',
    areas: ['#1D5B6E', '#D96B27', '#1D7A74', '#8B2635', '#7A5C3E', '#4A6FA5'],
  };

  let DATA = null;
  const CHARTS = {};
  const RENDERED = {};

  const fmtInt = (n) => Math.round(n).toLocaleString('es-CL');
  const fmtDec = (n, d = 1) => Number(n).toLocaleString('es-CL', { minimumFractionDigits: d, maximumFractionDigits: d });
  const fmtSign = (n, d = 1, suf = '') => `${n > 0 ? '+' : n < 0 ? '−' : ''}${fmtDec(Math.abs(n), d)}${suf}`;
  const fmtM = (clp) => {
    const absM = Math.abs(clp) / 1e6;
    const sign = clp < 0 ? '−' : '';
    return `${sign}$${fmtDec(absM, 1)}M`;
  };

  /* Plugin Chart.js para dibujar barras de error horizontales (IC 95%) y líneas de referencia verticales/horizontales */
  const errorBarAndRefPlugin = {
    id: 'errorBarAndRef',
    afterDatasetsDraw(chart) {
      const opts = chart.options.plugins?.errorBarAndRef;
      if (!opts) return;
      const { ctx, chartArea, scales } = chart;
      ctx.save();

      // Líneas de referencia (verticales en x o horizontales en y)
      (opts.refLines || []).forEach((rl) => {
        ctx.save();
        ctx.strokeStyle = rl.color || C.petrol;
        ctx.lineWidth = rl.width || 1.8;
        if (rl.dash) ctx.setLineDash(rl.dash);
        ctx.beginPath();
        if (rl.axis === 'x' && scales.x) {
          const px = scales.x.getPixelForValue(rl.value);
          if (px >= chartArea.left && px <= chartArea.right) {
            ctx.moveTo(px, chartArea.top);
            ctx.lineTo(px, chartArea.bottom);
            ctx.stroke();
            if (rl.label) {
              ctx.setLineDash([]);
              ctx.fillStyle = rl.color || C.petrol;
              ctx.font = '600 11px "Source Sans 3", sans-serif';
              ctx.textAlign = px > (chartArea.left + chartArea.right) / 2 ? 'right' : 'left';
              ctx.fillText(rl.label, px + (ctx.textAlign === 'left' ? 5 : -5), chartArea.top + 12);
            }
          }
        } else if (rl.axis === 'y' && scales.y) {
          const py = scales.y.getPixelForValue(rl.value);
          if (py >= chartArea.top && py <= chartArea.bottom) {
            ctx.moveTo(chartArea.left, py);
            ctx.lineTo(chartArea.right, py);
            ctx.stroke();
          }
        }
        ctx.restore();
      });

      // Barras de error horizontales (IC 95% en gráficos de barras horizontales)
      if (opts.errorBars && scales.x && scales.y) {
        const meta = chart.getDatasetMeta(0);
        ctx.strokeStyle = '#2D3748';
        ctx.lineWidth = 1.6;
        opts.errorBars.forEach((eb, i) => {
          const bar = meta.data[i];
          if (!bar) return;
          const x1 = scales.x.getPixelForValue(eb.low);
          const x2 = scales.x.getPixelForValue(eb.high);
          const y = bar.y;
          ctx.beginPath();
          ctx.moveTo(x1, y);
          ctx.lineTo(x2, y);
          ctx.moveTo(x1, y - 4);
          ctx.lineTo(x1, y + 4);
          ctx.moveTo(x2, y - 4);
          ctx.lineTo(x2, y + 4);
          ctx.stroke();
        });
      }
      ctx.restore();
    },
  };

  function makeChart(id, config) {
    if (CHARTS[id]) CHARTS[id].destroy();
    const el = document.getElementById(id);
    if (!el) return null;
    Chart.defaults.font.family = '"Source Sans 3", system-ui, sans-serif';
    Chart.defaults.color = C.slate;
    CHARTS[id] = new Chart(el, config);
    return CHARTS[id];
  }

  /* ================= MODAL DE DESCRIPCIONES / POP-UPS ================= */
  const backdrop = document.getElementById('pa-modal-backdrop');
  const modalTitle = document.getElementById('pa-modal-title');
  const modalBody = document.getElementById('pa-modal-body');
  const modalClose = document.getElementById('pa-modal-close');

  function openModal(title, html) {
    modalTitle.textContent = title;
    modalBody.innerHTML = html;
    backdrop.hidden = false;
    backdrop.classList.add('open');
    modalClose.focus();
  }

  function closeModal() {
    backdrop.classList.remove('open');
    backdrop.hidden = true;
  }

  modalClose.addEventListener('click', closeModal);
  backdrop.addEventListener('click', (e) => { if (e.target === backdrop) closeModal(); });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !backdrop.hidden) closeModal(); });

  function getInfoContent(key) {
    if (!DATA) return ['Descripción', ''];
    if (key === 'causal-metodos') {
      const rows = DATA.p4.g1_metodos.map((r) =>
        `<tr><td><strong>${r.metodo}</strong></td><td class="num">${fmtSign(r.efecto_pp, 2, ' pp')}</td><td class="num">[${fmtSign(r.ic_inf, 2)}; ${fmtSign(r.ic_sup, 2)}] (n.s.)</td></tr>`
      ).join('');
      return [
        'Métodos causales vs. verdad del escenario (G1)',
        `<p><strong>Descripción:</strong> Compara cuatro formas de estimar el impacto de tomar cursos electivos sobre la renuncia a 12 meses. Ninguno observa la ambición oculta <em>U</em>, por lo que sus estimaciones se desvían del efecto verdadero (<strong>−1,53 pp</strong>) y ninguno alcanza significancia al 95 % (todos sus IC cruzan 0).</p>
         <ul>
           <li><strong>Ingenuo:</strong> diferencia simple sin ajustar perfil previo.</li>
           <li><strong>Regresión ajustada:</strong> controla antigüedad, salario, equipo, desempeño y clima.</li>
           <li><strong>IPW:</strong> pondera por probabilidad inversa de tomar curso (propensity score).</li>
           <li><strong>AIPW (DML):</strong> doblemente robusto con cross-fitting por empleado; estándar moderno cuando no hay confusión oculta.</li>
         </ul>
         <div class="tabla-wrap"><table class="pa-table"><thead><tr><th>Método</th><th class="num">Efecto</th><th class="num">IC 95 %</th></tr></thead><tbody>${rows}</tbody></table></div>
         <div class="pa-modal-meta">Ref.: Hernán &amp; Robins (2020) · Chernozhukov et al. (2018) · Kennedy (2023). Ver detalles en P7.</div>`,
      ];
    }
    if (key === 'confusor-u') {
      return [
        'Confusor no observado U y estrés en simulación (G3)',
        `<p><strong>Descripción:</strong> Representa factores reales que una planilla de RR. HH. no registra (como ambición individual o búsqueda activa de empleo fuera). Las personas con mayor <em>U</em> toman más cursos electivos y también renuncian más.</p>
         <p><strong>Qué muestra G3:</strong> Varía la intensidad de <em>U</em> entre <code>0×</code> y <code>2×</code> sobre 20 réplicas. Cuando <code>U = 0</code> (sin confusión oculta), AIPW (−1,73 pp) y Regresión (−1,43 pp) rodean el efecto verdadero (−1,53 pp); al aumentar <em>U</em>, el sesgo positivo arrastra a los estimadores por sobre cero.</p>
         <div class="pa-modal-meta">Ref.: VanderWeele &amp; Ding (2017) · E-value retención = 1,53.</div>`,
      ];
    }
    if (key === 'twfe-presencial') {
      const rows = DATA.p4.g4_presencialidad.map((r) =>
        `<tr><td><strong>${r.grupo}</strong></td><td class="num">${fmtSign(r.efecto_pp, 2, ' pp')}</td><td class="num">[${fmtSign(r.ic_inf, 2)}; ${fmtSign(r.ic_sup, 2)}]</td><td class="num">${fmtDec(r.p_valor, 3)}</td></tr>`
      ).join('');
      return [
        'TWFE — Efectos Fijos Bidireccionales en Presencialidad (G4)',
        `<p><strong>Descripción:</strong> Compara a cada equipo consigo mismo cuando aumentan los días presenciales en meses críticos, sin mezclar equipos con políticas distintas.</p>
         <p><strong>Qué calcula:</strong> Cambio anualizado en renuncia (pp/año) por +1 día presencial/semana absorbiendo <code>equipo × tramo</code> y <code>mes × tramo</code> (96.058 obs., errores clusterizados por equipo). Ningún tramo es significativo al 95 % (IC cruzan 0); en traslados &gt; 60 min el alza es marginal (p = 0,105).</p>
         <div class="tabla-wrap"><table class="pa-table"><thead><tr><th>Traslado</th><th class="num">Efecto/año</th><th class="num">IC 95 %</th><th class="num">p-valor</th></tr></thead><tbody>${rows}</tbody></table></div>
         <div class="pa-modal-meta">Ref.: Angrist &amp; Pischke (2009).</div>`,
      ];
    }
    if (key === 'roi-sence') {
      const mult = parseFloat(document.getElementById('p4-mult').value);
      const calc = computeROI('ROI Integral (Retención + Productividad)', mult);
      const solo = computeROI('Solo Retención (sin productividad)', mult);
      return [
        'Evaluación económica · ROI, SENCE y desempeño',
        `<p><strong>Descripción:</strong> Contrasta el costo anual total de los 527 cursos electivos (pago directo a proveedores $241,2M + horas laborales $165,4M = <strong>$406,6M</strong>) frente a la franquicia tributaria SENCE ($58,5M) y los beneficios económicos.</p>
         <p><strong>Por qué importa comparar ambos escenarios:</strong> Evitar ~8 renuncias al año recupera apenas el <strong>39,8 %</strong> del costo bruto (ROI negativo). El programa solo alcanza retorno positivo al incorporar la ganancia causal en desempeño (+0,20 DE, valorizada con SD<sub>y</sub> = 15 % conservador).</p>
         <div class="pa-modal-kpis">
           <div class="pa-modal-kpi"><span>ROI Integral (c/SENCE)</span><strong style="color:#1D7A74">${fmtSign(calc.roiSence, 1, '%')}</strong></div>
           <div class="pa-modal-kpi"><span>Solo retención (c/SENCE)</span><strong style="color:#8B2635">${fmtSign(solo.roiSence, 1, '%')}</strong></div>
           <div class="pa-modal-kpi"><span>Desempeño (efectos fijos)</span><strong>+${fmtDec(DATA.p4.prod_avg_de, 2)} DE</strong></div>
         </div>
         <div class="pa-modal-meta">Ref.: Ley N° 19.518 (SENCE Chile, Arts. 36–37) · Schmidt &amp; Hunter (1998) · Cascio &amp; Boudreau (2011).</div>`,
      ];
    }
    if (key === 'prod-fe') {
      return [
        'Efecto en desempeño con efectos fijos de persona y mes',
        `<p><strong>Descripción:</strong> Sigue la evaluación de desempeño de cada persona mes a mes alrededor de un curso electivo completado, usando únicamente los registros de RR. HH. (sin acceder a la variable oculta <em>U</em>). Al comparar a cada persona consigo misma en el tiempo, sus rasgos fijos no medidos se cancelan.</p>
         <p><strong>Cómo leer el eje horizontal:</strong> <code>h = −2</code> y <code>h = −1</code> son meses de control previos (sin alza previa: p = 0,78 y 0,33); <code>h = 0</code> es el mes en que cursa el electivo; y <code>h = +1..+12</code> son los meses posteriores, donde la ganancia promedia <strong>+0,20 DE</strong> (p &lt; 0,0001).</p>
         <div class="pa-modal-meta">Método: Proyecciones Locales con efectos fijos · Ref.: Jordà (2005) · Sun &amp; Abraham (2021).</div>`,
      ];
    }
    if (key === 'pred-metricas') {
      const mod = document.getElementById('p5-mod').value;
      const part = document.getElementById('p5-part').value;
      const k = DATA.p5.slices[`${mod}|${part}`].kpis;
      return [
        '¿Qué mide cada indicador del modelo predictivo?',
        `<p><strong>PR-AUC (qué mide):</strong> Evalúa qué tan bien detecta el modelo a quienes renuncian cuando renunciar es poco frecuente (~6 de cada 100 personas en 6 meses). Va de 0 a 1: elegir personas al azar daría un valor igual a la tasa real (~0,06); mientras más arriba de esa base, mejor concentra renuncias reales.</p>
         <p><strong>ROC-AUC (qué mide):</strong> Mide si el modelo ordena bien de mayor a menor riesgo. Si tomas al azar a 1 persona que sí renuncia y a 1 que se queda, es la probabilidad de que asigne mayor riesgo a quien renuncia (50 % = lanzar una moneda; 100 % = perfecto).</p>
         <p><strong>Brier Score (qué mide):</strong> Mide si los porcentajes de riesgo son realistas (error promedio entre la probabilidad predicha y lo que ocurrió de verdad). Va de 0 (perfecto) a 1 (pésimo): mientras más cerca de 0, más confiables son las probabilidades.</p>
         <p><strong>Recall Top 10 %:</strong> Qué porcentaje de todas las renuncias futuras queda cubierto si RR. HH. enfoca acciones preventivas únicamente en el 10 % de mayor riesgo (vs. 10 % al azar).</p>
         <div class="pa-modal-kpis">
           <div class="pa-modal-kpi"><span>PR-AUC (persona)</span><strong>${fmtDec(k.pr_auc_persona, 3)}</strong></div>
           <div class="pa-modal-kpi"><span>ROC-AUC (persona)</span><strong>${fmtDec(k.roc_auc_persona, 3)}</strong></div>
           <div class="pa-modal-kpi"><span>Brier Score</span><strong>${fmtDec(k.brier, 4)}</strong></div>
         </div>
         <div class="pa-modal-meta">Valores activos: ${mod} · ${part}. Ref.: Riley et al. (2020/2021) · Collins et al. (2016) · van Houwelingen &amp; Putter (2012).</div>`,
      ];
    }
    if (key === 'shap') {
      return [
        'SHAP — Valores de Shapley por coaliciones',
        `<p><strong>Descripción:</strong> Mide cuánto empuja cada bloque de variables (clima de equipo, área, salario relativo) la probabilidad predicha de renuncia. No prueba causalidad.</p>
         <p><strong>Qué calcula:</strong> Impacto medio absoluto |φ| sobre 15 coaliciones coherentes (agrupando variables acopladas como presencialidad y traslado, antigüedad, engagement y desempeño) con 32 permutaciones antitéticas y error de eficiencia &lt; 10⁻⁶, evitando combinaciones imposibles.</p>
         <div class="pa-modal-meta">Ref.: Lundberg &amp; Lee (2017) · Aas, Jullum &amp; Løland (2021).</div>`,
      ];
    }
    return ['Descripción', ''];
  }

  document.addEventListener('click', (e) => {
    const btn = e.target.closest('.pa-info-btn');
    if (!btn) return;
    const [t, html] = getInfoContent(btn.dataset.info);
    openModal(t, html);
  });

  /* ================= HELPERS HEATMAP ================= */
  function hmColor(val, maxVal, palette = 'orange') {
    if (val === null || val === undefined) return { bg: '#F5F2EC', fg: '#8B918C' };
    const ratio = Math.min(1, Math.max(0, val / maxVal));
    if (palette === 'teal') {
      const colors = ['#EEF6F5', '#D2EAE7', '#9FD4CE', '#5BAFA6', '#1D7A74'];
      const idx = Math.min(4, Math.floor(ratio * 5));
      return { bg: colors[idx], fg: idx >= 4 ? '#FFFFFF' : '#1C2321' };
    }
    const colors = ['#FFF6EE', '#FDE2CC', '#F5B98A', '#E5854B', '#B84A27'];
    const idx = Math.min(4, Math.floor(ratio * 5));
    return { bg: colors[idx], fg: idx >= 4 ? '#FFFFFF' : '#1C2321' };
  }

  /* ================= P1: RESUMEN EJECUTIVO ================= */
  function renderP1() {
    const area = document.getElementById('p1-area').value;
    const sc = DATA.p1_by_area[area];
    const k = sc.kpis;
    const dDot = k.dot_cierre - k.dot_cierre_aa;
    const dRot = k.rot_vol_12m - k.rot_vol_12m_aa;

    const kpis = [
      { title: 'Dotación al cierre', val: fmtInt(k.dot_cierre), sub: `AA: ${fmtInt(k.dot_cierre_aa)} (${dDot >= 0 ? '+' : '−'}${fmtInt(Math.abs(dDot))})`, cls: '' },
      { title: 'Rotación voluntaria 12m', val: `${fmtDec(k.rot_vol_12m, 1)}%`, sub: `${fmtInt(k.renuncias_12m)} renuncias · AA: ${fmtDec(k.rot_vol_12m_aa, 1)}% (${fmtSign(dRot, 1, ' pp')})`, cls: 'warn' },
      { title: 'Rotación temprana (<12m)', val: `${fmtDec(k.rot_temp_12m, 1)}%`, sub: `AA: ${fmtDec(k.rot_temp_12m_aa, 1)}% · Primer año crítico`, cls: 'warn' },
      { title: 'Participación electivo 12m', val: `${fmtDec(k.part_elec_12m, 1)}%`, sub: `${fmtDec(k.hrs_elec_pp, 2)} h/persona · AA: ${fmtDec(k.part_elec_12m_aa, 1)}%`, cls: 'pos' },
      { title: '% Teletrabajo (últ. mes)', val: `${fmtDec(k.tele_pct, 1)}%`, sub: `AA: ${fmtDec(k.tele_pct_aa, 1)}% sobre días trabajados`, cls: '' },
      { title: 'Ausentismo / Engagement', val: `${fmtDec(k.aus_pct, 1)}%`, sub: `Lic.+perm. (AA ${fmtDec(k.aus_pct_aa, 1)}%) · Eng.: ${fmtDec(k.engagement, 1)}`, cls: '' },
    ];
    document.getElementById('p1-kpis').innerHTML = kpis.map((c) => `
      <div class="pa-kpi">
        <div class="pa-kpi-title">${c.title}</div>
        <div class="pa-kpi-val ${c.cls}">${c.val}</div>
        <div class="pa-kpi-sub">${c.sub}</div>
      </div>`).join('');

    makeChart('ch-p1-g1', {
      type: 'bar',
      data: {
        labels: DATA.meses,
        datasets: [
          { type: 'line', label: 'Dotación cierre', data: sc.series.dot, borderColor: C.petrol, backgroundColor: C.petrol, yAxisID: 'y1', tension: 0.25, pointRadius: 0, borderWidth: 2.5 },
          { label: 'Ingresos', data: sc.series.ing, backgroundColor: 'rgba(29, 122, 116, 0.72)', yAxisID: 'y' },
          { label: 'Salidas', data: sc.series.sal, backgroundColor: 'rgba(217, 107, 39, 0.78)', yAxisID: 'y' },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        scales: {
          x: { ticks: { maxTicksLimit: 8 }, grid: { display: false } },
          y: { position: 'left', title: { display: true, text: 'Ingresos / Salidas' }, grid: { color: C.grid } },
          y1: { position: 'right', title: { display: true, text: 'Dotación' }, grid: { drawOnChartArea: false } },
        },
        plugins: { legend: { position: 'top', labels: { boxWidth: 12 } } },
      },
    });

    makeChart('ch-p1-g2', {
      type: 'line',
      data: {
        labels: DATA.meses,
        datasets: [
          { label: 'Rotación voluntaria 12m (%)', data: sc.series.rot_vol_12m, borderColor: C.orange, backgroundColor: C.orange, tension: 0.25, pointRadius: 0, borderWidth: 2.5 },
          { label: 'Rotación involuntaria 12m (%)', data: sc.series.rot_inv_12m, borderColor: C.petrol, backgroundColor: C.petrol, tension: 0.25, pointRadius: 0, borderWidth: 2 },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        scales: {
          x: { ticks: { maxTicksLimit: 8 }, grid: { display: false } },
          y: { beginAtZero: true, ticks: { callback: (v) => `${v}%` }, grid: { color: C.grid } },
        },
        plugins: { legend: { position: 'top', labels: { boxWidth: 12 } } },
      },
    });

    const empAvg = DATA.p1_by_area['Todas'].kpis.rot_vol_12m;
    makeChart('ch-p1-g3', {
      type: 'bar',
      data: {
        labels: DATA.p1_rot_area.map((r) => r.area),
        datasets: [{ label: 'Rotación 12m (%)', data: DATA.p1_rot_area.map((r) => r.rot), backgroundColor: DATA.p1_rot_area.map((r) => r.area === area ? C.orange : C.petrol), borderRadius: 4 }],
      },
      options: {
        indexAxis: 'y', responsive: true, maintainAspectRatio: false,
        scales: { x: { beginAtZero: true, ticks: { callback: (v) => `${v}%` }, grid: { color: C.grid } }, y: { grid: { display: false } } },
        plugins: {
          legend: { display: false },
          errorBarAndRef: { refLines: [{ axis: 'x', value: empAvg, color: C.orange, dash: [4, 4], label: `Prom. ${fmtDec(empAvg, 1)}%` }] },
        },
      },
      plugins: [errorBarAndRefPlugin],
    });

    makeChart('ch-p1-g4', {
      type: 'bar',
      data: {
        labels: DATA.p1_rot_banda.map((r) => r.banda),
        datasets: [{ label: 'Rotación 12m (%)', data: DATA.p1_rot_banda.map((r) => r.rot), backgroundColor: [C.orange, C.petrol, C.petrol, C.teal], borderRadius: 4 }],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        scales: { y: { beginAtZero: true, ticks: { callback: (v) => `${v}%` }, grid: { color: C.grid } }, x: { grid: { display: false } } },
        plugins: { legend: { display: false } },
      },
    });

    makeChart('ch-p1-g5', {
      type: 'bar',
      data: {
        labels: DATA.p1_mod_area.map((r) => r.area),
        datasets: [
          { label: 'Presencial', data: DATA.p1_mod_area.map((r) => r.pres_pct), backgroundColor: C.petrol },
          { label: 'Teletrabajo', data: DATA.p1_mod_area.map((r) => r.tele_pct), backgroundColor: C.teal },
          { label: 'Ausencias (incl. vac.)', data: DATA.p1_mod_area.map((r) => r.aus_pct), backgroundColor: C.orange },
        ],
      },
      options: {
        indexAxis: 'y', responsive: true, maintainAspectRatio: false,
        scales: {
          x: { stacked: true, max: 100, ticks: { callback: (v) => `${v}%` }, grid: { color: C.grid } },
          y: { stacked: true, grid: { display: false } },
        },
        plugins: { legend: { position: 'top', labels: { boxWidth: 11 } } },
      },
    });
  }

  /* ================= P2: ROTACIÓN Y DOTACIÓN ================= */
  function renderP2() {
    const area = document.getElementById('p2-area').value;
    const p = DATA.p1_by_area[area].puente_60m;

    // Cascada (barras flotantes)
    const b1 = [0, p.base];
    const b2 = [p.base, p.base + p.ingresos];
    const b3 = [p.base + p.ingresos + p.renuncias, p.base + p.ingresos];
    const afterRen = p.base + p.ingresos + p.renuncias;
    const b4 = [afterRen + p.despidos, afterRen];
    const b5 = [0, p.cierre];
    const rawVals = [p.base, p.ingresos, p.renuncias, p.despidos, p.cierre];

    makeChart('ch-p2-g1', {
      type: 'bar',
      data: {
        labels: ['Base', 'Ingresos', 'Renuncias', 'Despidos', 'Cierre'],
        datasets: [{
          data: [b1, b2, b3, b4, b5],
          backgroundColor: [C.petrol, C.teal, C.orange, C.crimson, '#2D3748'],
          borderRadius: 4,
        }],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        scales: { y: { beginAtZero: true, grid: { color: C.grid } }, x: { grid: { display: false } } },
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: { label: (ctx) => `${ctx.label}: ${rawVals[ctx.dataIndex] > 0 && ctx.dataIndex === 1 ? '+' : ''}${fmtInt(rawVals[ctx.dataIndex])}` } },
        },
      },
    });

    makeChart('ch-p2-g2', {
      type: 'line',
      data: {
        labels: DATA.p2_supervivencia.map((r) => `${r.mes_ant}m`),
        datasets: [{ label: 'Retención acumulada (%)', data: DATA.p2_supervivencia.map((r) => r.retencion_pct), borderColor: C.petrol, backgroundColor: 'rgba(29,91,110,0.1)', fill: true, pointRadius: 0, borderWidth: 2.5, tension: 0.2 }],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        scales: {
          x: { ticks: { maxTicksLimit: 7 }, title: { display: true, text: 'Antigüedad (meses)' }, grid: { display: false } },
          y: { min: 40, max: 100, ticks: { callback: (v) => `${v}%` }, grid: { color: C.grid } },
        },
        plugins: { legend: { display: false } },
      },
    });

    // G3 Heatmap Área × Antigüedad
    const hmRows = DATA.p2_heatmap.map((r) => {
      const tds = r.celdas.map((c) => {
        if (c.rot === null) return `<td class="hm-cell hm-empty" title="Suprimido: n = ${c.dot} < 20">n&lt;20</td>`;
        const st = hmColor(c.rot, 28, 'orange');
        return `<td class="hm-cell" style="background:${st.bg};color:${st.fg}" title="${c.ren} renuncias / dot. prom. ${c.dot}">${fmtDec(c.rot, 1)}%</td>`;
      }).join('');
      return `<tr><td><strong>${r.area}</strong></td>${tds}</tr>`;
    }).join('');
    document.getElementById('p2-heatmap-wrap').innerHTML = `
      <table class="pa-table">
        <thead><tr><th>Área</th>${DATA.bandas.map((b) => `<th style="text-align:center">${b}</th>`).join('')}</tr></thead>
        <tbody>${hmRows}</tbody>
      </table>`;

    makeChart('ch-p2-g4', {
      type: 'bar',
      data: {
        labels: DATA.p2_estacionalidad.map((r) => r.mes),
        datasets: [{ label: 'Tasa mensual (%)', data: DATA.p2_estacionalidad.map((r) => r.tasa_pct), backgroundColor: DATA.p2_estacionalidad.map((r) => r.tasa_pct >= 1.25 ? C.orange : C.petrol), borderRadius: 4 }],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        scales: { y: { beginAtZero: true, ticks: { callback: (v) => `${fmtDec(v, 1)}%` }, grid: { color: C.grid } }, x: { grid: { display: false } } },
        plugins: { legend: { display: false } },
      },
    });

    const eqs = area === 'Todas' ? DATA.p2_equipos : DATA.p2_equipos.filter((e) => e.area === area);
    const byAreaDatasets = DATA.areas.map((a, idx) => ({
      label: a,
      data: eqs.filter((e) => e.area === a).map((e) => ({ x: e.dot, y: e.rot, id: e.equipo_id, ren: e.ren })),
      backgroundColor: C.areas[idx % C.areas.length],
      pointRadius: 5.5,
    })).filter((ds) => ds.data.length > 0);

    makeChart('ch-p2-g5', {
      type: 'scatter',
      data: { datasets: byAreaDatasets },
      options: {
        responsive: true, maintainAspectRatio: false,
        scales: {
          x: { title: { display: true, text: 'Dotación promedio 12m' }, grid: { color: C.grid } },
          y: { title: { display: true, text: 'Rotación vol. 12m (%)' }, ticks: { callback: (v) => `${v}%` }, grid: { color: C.grid } },
        },
        plugins: {
          legend: { position: 'top', labels: { boxWidth: 10, font: { size: 11 } } },
          tooltip: { callbacks: { label: (ctx) => `${ctx.raw.id} (${ctx.dataset.label}): ${fmtDec(ctx.raw.y, 1)}% · dot. ${fmtDec(ctx.raw.x, 1)} (${ctx.raw.ren} ren.)` } },
        },
      },
    });

    const topList = area === 'Todas' ? DATA.p2_top10 : DATA.p2_equipos.filter((e) => e.area === area && e.dot >= 20).sort((a, b) => b.rot - a.rot).slice(0, 10);
    document.getElementById('p2-top10-wrap').innerHTML = `
      <table class="pa-table">
        <thead><tr><th>Equipo</th><th>Área</th><th class="num">Dot.</th><th class="num">Rot. 12m</th><th class="num">Brecha</th></tr></thead>
        <tbody>${topList.map((e) => `<tr><td><code>${e.equipo_id}</code></td><td>${e.area}</td><td class="num">${fmtDec(e.dot, 0)}</td><td class="num"><strong>${fmtDec(e.rot, 1)}%</strong></td><td class="num" style="color:${e.brecha_pp > 0 ? C.orange : C.teal}">${fmtSign(e.brecha_pp, 1, ' pp')}</td></tr>`).join('')}</tbody>
      </table>`;
  }

  /* ================= P3: FORMACIÓN ================= */
  function renderP3() {
    const k = DATA.p1_by_area['Todas'].kpis;
    document.getElementById('p3-kpis').innerHTML = [
      { title: 'Participación electiva 12m', val: `${fmtDec(k.part_elec_12m, 1)}%`, sub: `${fmtInt(k.personas_elec_12m)} personas distintas`, cls: 'pos' },
      { title: 'Inscripciones electivas 12m', val: fmtInt(k.inscripciones_elec_12m), sub: `Tasa de finalización: ${fmtDec(k.tasa_fin_12m, 1)}%`, cls: '' },
      { title: 'Inversión directa bruta 12m', val: fmtM(k.inversion_elec_12m), sub: 'Precio mercado CLP (sin SENCE ni horas)', cls: 'warn' },
      { title: 'Horas electivas / persona', val: `${fmtDec(k.hrs_elec_pp, 2)} h`, sub: 'Promedio 12m sobre dotación activa', cls: '' },
    ].map((c) => `<div class="pa-kpi"><div class="pa-kpi-title">${c.title}</div><div class="pa-kpi-val ${c.cls}">${c.val}</div><div class="pa-kpi-sub">${c.sub}</div></div>`).join('');

    const s = DATA.p1_by_area['Todas'].series;
    makeChart('ch-p3-g1', {
      type: 'bar',
      data: {
        labels: DATA.meses,
        datasets: [
          { label: 'Obligatorias (Ley Karin / Seg.)', data: s.h_obl, backgroundColor: C.petrol },
          { label: 'Electivas', data: s.h_elec, backgroundColor: C.orange },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        scales: { x: { stacked: true, ticks: { maxTicksLimit: 8 }, grid: { display: false } }, y: { stacked: true, grid: { color: C.grid } } },
        plugins: { legend: { position: 'top', labels: { boxWidth: 11 } } },
      },
    });

    makeChart('ch-p3-g2', {
      type: 'bar',
      data: {
        labels: DATA.p3_part_area.map((r) => r.area),
        datasets: [{ label: 'Participación 12m (%)', data: DATA.p3_part_area.map((r) => r.part), backgroundColor: C.teal, borderRadius: 4 }],
      },
      options: {
        indexAxis: 'y', responsive: true, maintainAspectRatio: false,
        scales: { x: { beginAtZero: true, ticks: { callback: (v) => `${v}%` }, grid: { color: C.grid } }, y: { grid: { display: false } } },
        plugins: { legend: { display: false } },
      },
    });

    const hmFormRows = DATA.p3_heatmap.map((r) => {
      const tds = r.celdas.map((c) => {
        if (c.part === null) return `<td class="hm-cell hm-empty" title="Suprimido: n = ${c.dot} < 20">n&lt;20</td>`;
        const st = hmColor(c.part, 35, 'teal');
        return `<td class="hm-cell" style="background:${st.bg};color:${st.fg}" title="${c.personas} pers. / dot. ${c.dot}">${fmtDec(c.part, 1)}%</td>`;
      }).join('');
      return `<tr><td><strong>${r.nivel}</strong></td>${tds}</tr>`;
    }).join('');
    document.getElementById('p3-heatmap-wrap').innerHTML = `
      <table class="pa-table">
        <thead><tr><th>Nivel</th>${DATA.bandas.map((b) => `<th style="text-align:center">${b}</th>`).join('')}</tr></thead>
        <tbody>${hmFormRows}</tbody>
      </table>`;

    makeChart('ch-p3-g4', {
      type: 'bar',
      data: {
        labels: DATA.p3_inv_cat.map((r) => r.categoria),
        datasets: [{ label: 'Inversión (millones CLP)', data: DATA.p3_inv_cat.map((r) => +(r.inversion_clp / 1e6).toFixed(1)), backgroundColor: C.petrol, borderRadius: 4 }],
      },
      options: {
        indexAxis: 'y', responsive: true, maintainAspectRatio: false,
        scales: { x: { beginAtZero: true, ticks: { callback: (v) => `$${v}M` }, grid: { color: C.grid } }, y: { grid: { display: false } } },
        plugins: { legend: { display: false } },
      },
    });

    makeChart('ch-p3-g5', {
      type: 'scatter',
      data: {
        datasets: DATA.areas.map((a, idx) => ({
          label: a,
          data: DATA.p2_equipos.filter((e) => e.area === a).map((e) => ({ x: e.part_elec, y: e.rot, id: e.equipo_id })),
          backgroundColor: C.areas[idx % C.areas.length],
          pointRadius: 5.5,
        })),
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        scales: {
          x: { title: { display: true, text: 'Participación electiva 12m (%)' }, ticks: { callback: (v) => `${v}%` }, grid: { color: C.grid } },
          y: { title: { display: true, text: 'Rotación vol. 12m (%)' }, ticks: { callback: (v) => `${v}%` }, grid: { color: C.grid } },
        },
        plugins: {
          legend: { position: 'top', labels: { boxWidth: 10, font: { size: 11 } } },
          tooltip: { callbacks: { label: (ctx) => `${ctx.raw.id} (${ctx.dataset.label}): part. ${fmtDec(ctx.raw.x, 1)}% · rot. ${fmtDec(ctx.raw.y, 1)}%` } },
        },
      },
    });
  }

  /* ================= P4: EFECTO CAUSAL Y ROI ================= */
  function computeROI(esc, mult) {
    const r = DATA.p4.roi_total[esc];
    const factor = mult / 0.75;
    const benRet = r.beneficio_retencion_base * factor;
    const benProd = r.beneficio_productividad;
    const benTot = benRet + benProd;
    const costoTot = r.costo_directo + r.costo_horas;
    const costoNeto = Math.max(r.costo_directo - r.credito_sence, 0) + r.costo_horas;
    return {
      costoDir: r.costo_directo,
      costoHrs: r.costo_horas,
      sence: r.credito_sence,
      renEv: r.renuncias_evitadas,
      benRet,
      benProd,
      benTot,
      costoTot,
      costoNeto,
      roiBruto: ((benTot - costoTot) / costoTot) * 100,
      roiSence: ((benTot - costoNeto) / costoNeto) * 100,
    };
  }

  function renderP4() {
    const seg = document.getElementById('p4-seg').value;
    const esc = document.getElementById('p4-esc').value;
    const mult = parseFloat(document.getElementById('p4-mult').value);
    document.getElementById('p4-mult-lbl').textContent = `${fmtDec(mult, 2)}×`;

    const calc = computeROI(esc, mult);
    const solo = computeROI('Solo Retención (sin productividad)', mult);
    const aipwTot = DATA.p4.g1_metodos.find((m) => m.metodo === 'AIPW').efecto_pp;

    const subBruto = esc.startsWith('ROI Integral')
      ? `${fmtDec(mult, 2)}× · Sin prod. (solo ret.): ${fmtSign(solo.roiBruto, 1, '%')}`
      : `${fmtDec(mult, 2)}× · Solo Retención (sin productividad)`;
    const subSence = esc.startsWith('ROI Integral')
      ? `SENCE ${fmtM(calc.sence)} · Sin prod. (solo ret.): ${fmtSign(solo.roiSence, 1, '%')}`
      : `Ley 19.518 (${fmtM(calc.sence)} crédito)`;

    document.getElementById('p4-kpis').innerHTML = [
      { title: 'Efecto verdadero (12m)', val: `${fmtSign(DATA.p4.ate_total, 2, ' pp')}`, sub: `ATE DGP · AIPW obs. (con U): ${fmtSign(aipwTot, 2, ' pp')} (n.s.)`, cls: '', info: 'causal-metodos' },
      { title: 'ROI formación (bruto)', val: fmtSign(calc.roiBruto, 1, '%'), sub: subBruto, cls: calc.roiBruto >= 0 ? 'pos' : 'neg', info: 'roi-sence' },
      { title: 'ROI escenario SENCE Chile', val: fmtSign(calc.roiSence, 1, '%'), sub: subSence, cls: calc.roiSence >= 0 ? 'pos' : 'neg', info: 'roi-sence' },
      { title: 'Renuncias evitadas (12m)', val: fmtSign(calc.renEv, 2), sub: `≈ ${Math.round(calc.renEv)} pers./año esperadas (527 cursos)`, cls: '', info: 'roi-sence' },
      { title: 'Beneficio total (CLP)', val: fmtM(calc.benTot), sub: `Retención ${fmtM(calc.benRet)} + Prod. ${fmtM(calc.benProd)}`, cls: 'pos', info: 'roi-sence' },
    ].map((c) => `
      <div class="pa-kpi">
        <div class="pa-kpi-head"><div class="pa-kpi-title">${c.title}</div><button type="button" class="pa-info-btn" data-info="${c.info}" aria-label="Ver detalle de ${c.title}">?</button></div>
        <div class="pa-kpi-val ${c.cls}">${c.val}</div>
        <div class="pa-kpi-sub">${c.sub}</div>
      </div>`).join('');

    // G1 · Métodos con barras de error IC 95%
    const g1 = DATA.p4.g1_metodos;
    makeChart('ch-p4-g1', {
      type: 'bar',
      data: {
        labels: g1.map((r) => r.metodo),
        datasets: [{ label: 'Efecto estimado (pp)', data: g1.map((r) => r.efecto_pp), backgroundColor: C.orange, borderRadius: 4, barPercentage: 0.58 }],
      },
      options: {
        indexAxis: 'y', responsive: true, maintainAspectRatio: false,
        scales: {
          x: { min: -2.8, max: 4.3, ticks: { callback: (v) => `${v} pp` }, grid: { color: C.grid } },
          y: { grid: { display: false } },
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const r = g1[ctx.dataIndex];
                return [`Efecto: ${fmtSign(r.efecto_pp, 2, ' pp')}`, `IC 95%: [${fmtSign(r.ic_inf, 2)}; ${fmtSign(r.ic_sup, 2)}] pp (n.s., cruza 0)`];
              },
            },
          },
          errorBarAndRef: {
            errorBars: g1.map((r) => ({ low: r.ic_inf, high: r.ic_sup })),
            refLines: [
              { axis: 'x', value: 0, color: '#8B918C', width: 1.2 },
              { axis: 'x', value: DATA.p4.ate_total, color: C.petrol, dash: [4, 4], label: `Verdad (${fmtSign(DATA.p4.ate_total, 2)})` },
            ],
          },
        },
      },
      plugins: [errorBarAndRefPlugin],
    });

    // G2 · Heterogeneidad
    const g2 = DATA.p4.g2_hetero[seg];
    document.getElementById('p4-g2-title').textContent = `G2 · Efectos heterogéneos por ${seg.toLowerCase()}`;
    makeChart('ch-p4-g2', {
      type: 'bar',
      data: {
        labels: g2.map((r) => r.segmento),
        datasets: [{ label: 'Efecto verdadero (pp)', data: g2.map((r) => r.efecto_pp), backgroundColor: C.petrol, borderRadius: 4 }],
      },
      options: {
        indexAxis: 'y', responsive: true, maintainAspectRatio: false,
        scales: { x: { max: 0, ticks: { callback: (v) => `${v} pp` }, grid: { color: C.grid } }, y: { grid: { display: false } } },
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: { label: (ctx) => `ATE: ${fmtSign(g2[ctx.dataIndex].efecto_pp, 2, ' pp')} (EE ±${fmtDec(g2[ctx.dataIndex].ee_pp, 3)})` } },
        },
      },
    });

    // G3 · Sensibilidad U
    const g3Colors = { 'Ingenuo': C.orange, 'Regresión ajustada': C.petrol, 'IPW': C.teal, 'AIPW': C.ochre };
    makeChart('ch-p4-g3', {
      type: 'line',
      data: {
        labels: DATA.p4.g3_fuerzas.map((f) => `${fmtDec(f, 1)}×`),
        datasets: Object.keys(DATA.p4.g3_series).map((m) => ({
          label: m, data: DATA.p4.g3_series[m], borderColor: g3Colors[m], backgroundColor: g3Colors[m], tension: 0.25, borderWidth: 2.3, pointRadius: 3.5,
        })),
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        scales: {
          x: { title: { display: true, text: 'Fuerza confusor oculto U' }, grid: { display: false } },
          y: { ticks: { callback: (v) => `${v} pp` }, grid: { color: C.grid } },
        },
        plugins: {
          legend: { position: 'top', labels: { boxWidth: 10, font: { size: 11 } } },
          errorBarAndRef: { refLines: [{ axis: 'y', value: DATA.p4.ate_total, color: C.petrol, dash: [4, 4] }, { axis: 'y', value: 0, color: '#8B918C', width: 1 }] },
        },
      },
      plugins: [errorBarAndRefPlugin],
    });

    // G4 · Presencialidad TWFE con barras de error IC 95%
    const g4 = DATA.p4.g4_presencialidad;
    makeChart('ch-p4-g4', {
      type: 'bar',
      data: {
        labels: g4.map((r) => r.grupo),
        datasets: [{ label: 'pp/año (+1 día/sem)', data: g4.map((r) => r.efecto_pp), backgroundColor: g4.map((r) => r.efecto_pp >= 0 ? '#B57B24' : C.teal), borderRadius: 4, barPercentage: 0.58 }],
      },
      options: {
        indexAxis: 'y', responsive: true, maintainAspectRatio: false,
        scales: { x: { min: -6.5, max: 7.0, ticks: { callback: (v) => `${v} pp` }, grid: { color: C.grid } }, y: { grid: { display: false } } },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const r = g4[ctx.dataIndex];
                return [`Efecto: ${fmtSign(r.efecto_pp, 2, ' pp/año')}`, `IC 95%: [${fmtSign(r.ic_inf, 2)}; ${fmtSign(r.ic_sup, 2)}] (p = ${fmtDec(r.p_valor, 3)})`];
              },
            },
          },
          errorBarAndRef: {
            errorBars: g4.map((r) => ({ low: r.ic_inf, high: r.ic_sup })),
            refLines: [{ axis: 'x', value: 0, color: '#5A625E', width: 1.4 }],
          },
        },
      },
      plugins: [errorBarAndRefPlugin],
    });

    // G5 · Cascada ROI (reactiva)
    const cDir = -calc.costoDir / 1e6;
    const cHrs = -calc.costoHrs / 1e6;
    const cSnc = calc.sence / 1e6;
    const cRet = calc.benRet / 1e6;
    const cPrd = calc.benProd / 1e6;
    let acc = 0;
    const wfBars = [];
    const wfColors = [];
    const wfLabels = ['Costo directo', 'Costo horas', 'Crédito SENCE', 'Benef. retención', 'Benef. productiv.', 'Saldo neto'];
    [cDir, cHrs, cSnc, cRet, cPrd].forEach((v) => {
      const start = acc;
      acc += v;
      wfBars.push([Math.min(start, acc), Math.max(start, acc)]);
      wfColors.push(v < 0 ? '#B84A27' : C.teal);
    });
    wfBars.push([Math.min(0, acc), Math.max(0, acc)]);
    wfColors.push('#2D3748');
    const wfRaw = [cDir, cHrs, cSnc, cRet, cPrd, acc];

    makeChart('ch-p4-g5', {
      type: 'bar',
      data: { labels: wfLabels, datasets: [{ data: wfBars, backgroundColor: wfColors, borderRadius: 4 }] },
      options: {
        responsive: true, maintainAspectRatio: false,
        scales: { y: { ticks: { callback: (v) => `$${v}M` }, grid: { color: C.grid } }, x: { ticks: { font: { size: 10.5 } }, grid: { display: false } } },
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: { label: (ctx) => `${ctx.label}: ${fmtSign(wfRaw[ctx.dataIndex], 1, 'M CLP')}` } },
          errorBarAndRef: { refLines: [{ axis: 'y', value: 0, color: '#5A625E', width: 1.2 }] },
        },
      },
      plugins: [errorBarAndRefPlugin],
    });

    // G6 · Sensibilidad ROI vs múltiplo + curva fija Solo Retención SENCE
    const sr = DATA.p4.sensibilidad_roi[esc];
    const srSolo = DATA.p4.sensibilidad_roi['Solo Retención (sin productividad)'];
    makeChart('ch-p4-g6', {
      type: 'line',
      data: {
        labels: sr.multiplos.map((m) => `${fmtDec(m, 2)}×`),
        datasets: [
          { label: 'ROI SENCE (activo)', data: sr.roi_sence, borderColor: C.teal, backgroundColor: C.teal, borderWidth: 2.5, pointRadius: 3.5, tension: 0.15 },
          { label: 'ROI bruto (activo)', data: sr.roi_bruto, borderColor: C.orange, backgroundColor: C.orange, borderWidth: 2.3, pointRadius: 3, tension: 0.15 },
          { label: 'Ref.: Solo retención (c/SENCE)', data: srSolo.roi_sence, borderColor: C.crimson, backgroundColor: C.crimson, borderDash: [6, 4], borderWidth: 2.2, pointRadius: 3, tension: 0.15 },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        scales: {
          x: { title: { display: true, text: 'Múltiplo costo de reemplazo' }, grid: { display: false } },
          y: { ticks: { callback: (v) => `${v}%` }, grid: { color: C.grid } },
        },
        plugins: {
          legend: { position: 'top', labels: { boxWidth: 10, font: { size: 11 } } },
          errorBarAndRef: { refLines: [{ axis: 'y', value: 0, color: '#2D3748', dash: [4, 4] }] },
        },
      },
      plugins: [errorBarAndRefPlugin],
    });

    // Anexo: Proyecciones Locales FE desempeño
    const lp = DATA.p4.productividad_lp;
    makeChart('ch-p4-lp', {
      type: 'line',
      data: {
        labels: lp.map((r) => `h = ${r.h > 0 ? '+' : ''}${r.h}`),
        datasets: [
          { label: 'Efecto desempeño (pts 1–5)', data: lp.map((r) => r.pts), borderColor: C.teal, backgroundColor: C.teal, borderWidth: 2.5, pointRadius: 4, tension: 0.2 },
          { label: 'IC 95 % sup.', data: lp.map((r) => r.ic_sup), borderColor: 'rgba(29,122,116,0.3)', borderDash: [3, 3], pointRadius: 0, fill: false },
          { label: 'IC 95 % inf.', data: lp.map((r) => r.ic_inf), borderColor: 'rgba(29,122,116,0.3)', backgroundColor: 'rgba(29,122,116,0.12)', borderDash: [3, 3], pointRadius: 0, fill: '-1' },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        scales: {
          x: { grid: { display: false } },
          y: { ticks: { callback: (v) => `${fmtDec(v, 2)}` }, grid: { color: C.grid } },
        },
        plugins: {
          legend: { position: 'top', labels: { boxWidth: 10, filter: (item) => item.datasetIndex === 0 } },
          errorBarAndRef: { refLines: [{ axis: 'y', value: 0, color: '#5A625E', width: 1.2 }] },
        },
      },
      plugins: [errorBarAndRefPlugin],
    });
  }

  /* ================= P5: RIESGO PREDICTIVO ================= */
  function renderP5() {
    const mod = document.getElementById('p5-mod').value;
    const part = document.getElementById('p5-part').value;
    const area = document.getElementById('p5-area').value;
    const sl = DATA.p5.slices[`${mod}|${part}`];
    const k = sl.kpis;

    document.getElementById('p5-kpis').innerHTML = [
      { title: 'PR-AUC (persona-mes)', val: fmtDec(k.pr_auc, 3), sub: `Landmark persona: ${fmtDec(k.pr_auc_persona, 3)} (azar ≈ ${fmtDec(k.tasa_base / 100, 2)})`, cls: 'warn' },
      { title: 'Recall Top 10 %', val: `${fmtDec(k.recall_top10, 1)}%`, sub: `Precisión Top 10%: ${fmtDec(k.precision_top10, 1)}% · ROC: ${fmtDec(k.roc_auc_persona, 3)}`, cls: 'pos' },
      { title: 'Brier Score', val: fmtDec(k.brier, 4), sub: 'Realismo probabilístico (0 = perfecto)', cls: '' },
      { title: 'Tasa base (6m)', val: `${fmtDec(k.tasa_base, 1)}%`, sub: `${fmtInt(k.n_personas)} pers. · ${fmtInt(k.n_renuncias)} renuncias únicas`, cls: '' },
    ].map((c) => `
      <div class="pa-kpi">
        <div class="pa-kpi-head"><div class="pa-kpi-title">${c.title}</div><button type="button" class="pa-info-btn" data-info="pred-metricas" aria-label="Ver qué mide ${c.title}">?</button></div>
        <div class="pa-kpi-val ${c.cls}">${c.val}</div>
        <div class="pa-kpi-sub">${c.sub}</div>
      </div>`).join('');

    makeChart('ch-p5-g1', {
      type: 'line',
      data: {
        labels: sl.captura.x.map((x) => `${fmtDec(x, 0)}%`),
        datasets: [
          { label: mod, data: sl.captura.y, borderColor: C.orange, backgroundColor: C.orange, borderWidth: 2.5, pointRadius: 2.5, tension: 0.2 },
          { label: 'Azar (diagonal)', data: sl.captura.x, borderColor: '#8B918C', borderDash: [5, 5], borderWidth: 1.8, pointRadius: 0 },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        scales: {
          x: { title: { display: true, text: '% población ordenada por riesgo' }, grid: { display: false } },
          y: { min: 0, max: 100, ticks: { callback: (v) => `${v}%` }, grid: { color: C.grid } },
        },
        plugins: { legend: { position: 'top', labels: { boxWidth: 11 } } },
      },
    });

    makeChart('ch-p5-g2', {
      type: 'line',
      data: {
        labels: sl.calibracion.tramo.map((t) => `D${t}`),
        datasets: [
          { label: 'Prob. predicha', data: sl.calibracion.pred, borderColor: C.petrol, backgroundColor: C.petrol, borderWidth: 2.4, pointRadius: 3, tension: 0.2 },
          { label: 'Tasa observada', data: sl.calibracion.obs, borderColor: C.orange, backgroundColor: C.orange, borderWidth: 2.4, pointRadius: 3, tension: 0.2 },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        scales: {
          x: { title: { display: true, text: 'Decil de riesgo predicho' }, grid: { display: false } },
          y: { beginAtZero: true, ticks: { callback: (v) => `${v}%` }, grid: { color: C.grid } },
        },
        plugins: { legend: { position: 'top', labels: { boxWidth: 11 } } },
      },
    });

    const sh = DATA.p5.shap[mod];
    makeChart('ch-p5-g3', {
      type: 'bar',
      data: {
        labels: sh.map((r) => r.variable),
        datasets: [{ label: '|SHAP| medio', data: sh.map((r) => r.val), backgroundColor: C.petrol, borderRadius: 4 }],
      },
      options: {
        indexAxis: 'y', responsive: true, maintainAspectRatio: false,
        scales: { x: { beginAtZero: true, grid: { color: C.grid } }, y: { ticks: { font: { size: 11 } }, grid: { display: false } } },
        plugins: { legend: { display: false } },
      },
    });

    const g4Area = area === 'Todas' ? sl.riesgo_area : sl.riesgo_area.filter((r) => r.area === area);
    makeChart('ch-p5-g4', {
      type: 'bar',
      data: {
        labels: g4Area.map((r) => r.area),
        datasets: [{ label: '% en Top 10 %', data: g4Area.map((r) => r.pct_alto), backgroundColor: C.orange, borderRadius: 4 }],
      },
      options: {
        indexAxis: 'y', responsive: true, maintainAspectRatio: false,
        scales: { x: { beginAtZero: true, ticks: { callback: (v) => `${v}%` }, grid: { color: C.grid } }, y: { grid: { display: false } } },
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: { label: (ctx) => `${fmtDec(g4Area[ctx.dataIndex].pct_alto, 1)}% en riesgo alto · Prob. media 6m: ${fmtDec(g4Area[ctx.dataIndex].prob_6m, 1)}% (n=${fmtInt(g4Area[ctx.dataIndex].n)})` } },
        },
      },
    });

    // G5 Matriz Área × Nivel
    const matRows = (area === 'Todas' ? sl.matriz : sl.matriz.filter((r) => r.area === area)).map((r) => {
      const tds = r.celdas.map((v) => {
        if (v === null) return `<td class="hm-cell hm-empty" title="Suprimido: n < 20">n&lt;20</td>`;
        const st = hmColor(v, 36, 'orange');
        return `<td class="hm-cell" style="background:${st.bg};color:${st.fg}">${fmtDec(v, 1)}%</td>`;
      }).join('');
      return `<tr><td><strong>${r.area}</strong></td>${tds}</tr>`;
    }).join('');
    document.getElementById('p5-heatmap-wrap').innerHTML = `
      <table class="pa-table">
        <thead><tr><th>Área</th>${DATA.niveles.map((n) => `<th style="text-align:center">${n}</th>`).join('')}</tr></thead>
        <tbody>${matRows}</tbody>
      </table>`;

    // G6 Equidad por género (sin columna Modelo redundante)
    document.getElementById('p5-equidad-wrap').innerHTML = `
      <table class="pa-table">
        <thead><tr><th>Género</th><th class="num">% Top10</th><th class="num">Recall</th><th class="num">Prec.</th><th class="num">Pers.</th><th class="num">Ren.</th></tr></thead>
        <tbody>${sl.equidad.map((e) => `<tr><td><strong>${e.grupo}</strong></td><td class="num">${fmtDec(e.sel, 1)}%</td><td class="num">${fmtDec(e.recall, 1)}%</td><td class="num">${fmtDec(e.prec, 1)}%</td><td class="num">${fmtInt(e.personas)}</td><td class="num">${fmtInt(e.renuncias)}</td></tr>`).join('')}</tbody>
      </table>`;
  }

  /* ================= P6: CONCLUSIONES Y CALIDAD ================= */
  function renderP6() {
    document.getElementById('p6-val-wrap').innerHTML = `
      <table class="pa-table">
        <thead><tr><th>Chequeo automático</th><th style="width:76px;text-align:center">Estado</th></tr></thead>
        <tbody>${DATA.p6.validaciones.map((v) => `<tr><td>${v.chequeo}</td><td style="text-align:center"><span class="badge-ok">✓ ${v.resultado}</span></td></tr>`).join('')}</tbody>
      </table>`;

    document.getElementById('p6-sup-wrap').innerHTML = `
      <table class="pa-table">
        <thead><tr><th>Parámetro</th><th>Valor</th><th>Justificación</th></tr></thead>
        <tbody>${DATA.p6.supuestos.map((s) => `<tr><td><strong>${s.parametro}</strong></td><td>${s.valor}</td><td>${s.justificacion}</td></tr>`).join('')}</tbody>
      </table>`;

    const drawDic = (q = '') => {
      const needle = q.trim().toLowerCase();
      const rows = needle
        ? DATA.p6.diccionario.filter((d) => `${d.tabla} ${d.columna} ${d.descripcion}`.toLowerCase().includes(needle))
        : DATA.p6.diccionario;
      document.getElementById('p6-dic-wrap').innerHTML = `
        <table class="pa-table">
          <thead><tr><th>Tabla</th><th>Columna</th><th>Tipo</th><th>Descripción</th></tr></thead>
          <tbody>${rows.length ? rows.map((d) => `<tr><td><code>${d.tabla}</code></td><td><code>${d.columna}</code></td><td>${d.tipo}</td><td>${d.descripcion}</td></tr>`).join('') : '<tr><td colspan="4" style="text-align:center;color:var(--text-muted);padding:14px">Sin columnas que coincidan con la búsqueda.</td></tr>'}</tbody>
        </table>`;
    };
    drawDic('');
    document.getElementById('p6-dic-search').addEventListener('input', (e) => drawDic(e.target.value));
  }

  /* ================= P7: GLOSARIO Y BIBLIOGRAFÍA ================= */
  let p7Cat = 'Todas';
  function renderP7() {
    const cats = ['Todas', ...Array.from(new Set(DATA.p7.glosario.map((g) => g.categoria)))];
    const chipsEl = document.getElementById('p7-chips');
    chipsEl.innerHTML = cats.map((c) => `<button type="button" class="pa-chip ${c === p7Cat ? 'active' : ''}" data-cat="${c}">${c}</button>`).join('');

    const drawP7 = () => {
      const q = document.getElementById('p7-search').value.trim().toLowerCase();
      const match = (cat, text) => (p7Cat === 'Todas' || cat === p7Cat) && (!q || text.toLowerCase().includes(q));

      const gRows = DATA.p7.glosario.filter((g) => match(g.categoria, `${g.sigla} ${g.nombre_completo} ${g.explicacion_simple} ${g.que_calcula} ${g.cita_corta}`));
      document.getElementById('p7-glo-wrap').innerHTML = `
        <table class="pa-table">
          <thead><tr><th>Sigla</th><th>Nombre completo</th><th>Área</th><th>Descripción</th><th>Qué calcula</th><th>Cita</th></tr></thead>
          <tbody>${gRows.length ? gRows.map((g) => `<tr><td><strong>${g.sigla}</strong></td><td>${g.nombre_completo}</td><td>${g.categoria}</td><td>${g.explicacion_simple}</td><td>${g.que_calcula}</td><td>${g.cita_corta}</td></tr>`).join('') : '<tr><td colspan="6" style="text-align:center;color:var(--text-muted);padding:14px">Sin términos para este filtro.</td></tr>'}</tbody>
        </table>`;

      const bRows = DATA.p7.bibliografia.filter((b) => match(b.categoria, `${b.cita_corta} ${b.referencia_apa} ${b.uso_en_informe}`));
      document.getElementById('p7-bib-wrap').innerHTML = `
        <table class="pa-table">
          <thead><tr><th>Cita</th><th>Área</th><th>Referencia completa (APA / Ley)</th><th>Aplicación en este informe</th></tr></thead>
          <tbody>${bRows.length ? bRows.map((b) => `<tr><td><strong>${b.cita_corta}</strong></td><td>${b.categoria}</td><td>${b.referencia_apa}</td><td>${b.uso_en_informe}</td></tr>`).join('') : '<tr><td colspan="4" style="text-align:center;color:var(--text-muted);padding:14px">Sin referencias en esta categoría (usa «Todas» o cambia el filtro).</td></tr>'}</tbody>
        </table>`;
    };

    chipsEl.addEventListener('click', (e) => {
      const btn = e.target.closest('.pa-chip');
      if (!btn) return;
      p7Cat = btn.dataset.cat;
      chipsEl.querySelectorAll('.pa-chip').forEach((b) => b.classList.toggle('active', b.dataset.cat === p7Cat));
      drawP7();
    });
    document.getElementById('p7-search').addEventListener('input', drawP7);
    drawP7();
  }

  /* ================= NAVEGACIÓN DE PESTAÑAS ================= */
  function activateTab(tabKey) {
    document.querySelectorAll('.pa-tab').forEach((b) => b.setAttribute('aria-selected', b.dataset.tab === tabKey ? 'true' : 'false'));
    document.querySelectorAll('.pa-panel').forEach((p) => p.classList.toggle('active', p.id === `panel-${tabKey}`));
    if (!RENDERED[tabKey]) {
      RENDERED[tabKey] = true;
      if (tabKey === 'p1') renderP1();
      if (tabKey === 'p2') renderP2();
      if (tabKey === 'p3') renderP3();
      if (tabKey === 'p4') renderP4();
      if (tabKey === 'p5') renderP5();
      if (tabKey === 'p6') renderP6();
      if (tabKey === 'p7') renderP7();
    }
  }

  async function init() {
    try {
      const res = await fetch('assets/people-analytics/dashboard_data.json?v=20261228-1');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      DATA = await res.json();

      // Poblar selectores de áreas
      const opts = ['Todas', ...DATA.areas].map((a) => `<option value="${a}">${a === 'Todas' ? 'Todas las áreas (Empresa)' : a}</option>`).join('');
      ['p1-area', 'p2-area', 'p5-area'].forEach((id) => { document.getElementById(id).innerHTML = opts; });

      // Listeners reactivos
      document.getElementById('p1-area').addEventListener('change', renderP1);
      document.getElementById('p2-area').addEventListener('change', renderP2);
      ['p4-seg', 'p4-esc'].forEach((id) => document.getElementById(id).addEventListener('change', renderP4));
      document.getElementById('p4-mult').addEventListener('input', renderP4);
      document.getElementById('p4-mult').addEventListener('change', renderP4);
      ['p5-mod', 'p5-part', 'p5-area'].forEach((id) => document.getElementById(id).addEventListener('change', renderP5));

      document.querySelectorAll('.pa-tab').forEach((btn) => {
        btn.addEventListener('click', () => {
          activateTab(btn.dataset.tab);
          if (btn.scrollIntoView) btn.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' });
        });
      });

      activateTab('p1');
    } catch (err) {
      document.getElementById('panel-p1').innerHTML = `<div class="pa-notice">No se pudo cargar <code>assets/people-analytics/dashboard_data.json</code> (${err.message}). Si abres el HTML directo desde el disco (<code>file://</code>), levanta un servidor local o ábrelo desde GitHub Pages.</div>`;
    }
  }

  document.addEventListener('DOMContentLoaded', init);
})();
