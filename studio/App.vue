<script setup lang="ts">
import { onMounted, ref } from "vue";
import Studio from "./Studio.vue";
import { mountEditor } from "./editor.js";
const ready = ref(false);
onMounted(() => {
  mountEditor();
  ready.value = true;
});
</script>
<template>
  <div id="studio"><Studio v-if="ready" /></div>
  <div class="editor-panels">
    <div class="grid" id="configRuntimeView">
      <section class="panel">
        <div class="body">
          <div class="config-scroll">
            <div id="radioEntry"></div>
            <div id="configSections"></div>
          </div>
          <div class="actions">
            <button class="btn primary" id="saveBtn">Save Config</button>
            <button class="btn" id="reloadBtn">Reload Disk</button>
          </div>
        </div>
      </section>
    </div>

    <section class="planner-page hidden" id="plannerView">
      <section class="panel">
        <div class="panel-head">
          <div>
            <h2 id="plannerTitle">Resource Map</h2>
            <div class="subtle" id="plannerIntro">
              Plan `data_resource_blocks` on a large time-frequency canvas, snap selections to RE cells, then
              apply to TX or RX.
            </div>
          </div>
          <div class="flash" id="plannerFlash"></div>
        </div>
        <div class="body">
          <div class="planner-summary" id="plannerSummary"></div>
          <div id="plannerHost"></div>
          <div class="planner-targets">
            <button class="btn" id="loadPlannerTxBtn">Load from BS</button>
            <button class="btn" id="loadPlannerRxBtn">Load from UE</button>
            <button class="btn primary" id="applyPlannerTxBtn">Apply to BS</button>
            <button class="btn primary" id="applyPlannerRxBtn">Apply to UE</button>
          </div>
          <div class="planner-target-note" id="plannerTargetNote"></div>
        </div>
      </section>
    </section>
  </div>
  <div class="toast-stack" id="toastStack" aria-live="polite" aria-atomic="false"></div>
  <dialog id="hardware">
    <header>
      <strong>Hardware</strong><span id="hwSummary" aria-live="polite"></span>
      <button id="hwRefresh" type="button">Refresh</button><button id="hwClose" type="button">Close</button>
    </header>
    <div id="hwBody"></div>
  </dialog>
</template>
