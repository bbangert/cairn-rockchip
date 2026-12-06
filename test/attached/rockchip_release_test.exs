# The base as a Rockchip node sees it, this board attached from a built
# board directory. It runs in a core checkout's test environment, not in this
# project's `mix test`: tools/attached-test.sh builds the directory and runs
# it there. From the checkout it needs test/test_helper.exs, the stubs in
# test/support (`Cairn.NativeStub`, `Cairn.CairnOrtStub`, `Cairn.CanaryStub`),
# `Cairn.Board.Loader.attach/1`, and the checkout's own
# test/support/fixtures/models/stub.{rknn,onnx}, which the fixture profiles
# name relative to the working directory; core deleting any of them stops it.
# Not async: the attached board is VM-global.
defmodule Cairn.RockchipReleaseTest do
  use ExUnit.Case, async: false

  import Membrane.ChildrenSpec

  alias Cairn.Board.Loader
  alias Cairn.Config
  alias Cairn.Config.Profile
  alias Cairn.Native.{Drain, Health, Host}
  alias Cairn.NativeStub
  alias Cairn.Pipeline.DetectChain
  alias Cairn.Rockchip.{DecodeScale, Download}
  alias Cairn.Stage.Capabilities

  # the host's refusals log at :error on purpose
  @moduletag :rockchip_board
  @moduletag :capture_log
  @key {Loader, :board}
  @control NativeStub.control()

  # Absolute: the working directory is the core checkout's.
  @fixtures Path.expand("../support/fixtures", __DIR__)
  @stub_rknn Path.join(@fixtures, "models/stub.rknn")
  @stub_onnx Path.join(@fixtures, "models/stub.onnx")

  setup_all do
    dir = System.fetch_env!("CAIRN_ROCKCHIP_BOARD_DIR")
    before = :persistent_term.get(@key, :unset)

    on_exit(fn ->
      if before == :unset,
        do: :persistent_term.erase(@key),
        else: :persistent_term.put(@key, before)
    end)

    :persistent_term.erase(@key)
    :ok = Loader.attach(dir)
    :ok
  end

  defp map(profile, dirs, group \\ %{"allow_experimental" => true}) do
    %{
      "data_dir" => "tmp/cfg_test",
      "profile_dirs" => dirs,
      "plugins" => %{"det" => Map.put(group, "profile", profile)},
      "cameras" => [%{"id" => "cam_a", "rtsp_url" => "rtsp://h/1", "plugin" => "det"}]
    }
  end

  defp profile_dir(name, yaml) do
    dir = Path.join(System.tmp_dir!(), "cairn_rk_#{System.unique_integer([:positive])}")
    File.mkdir_p!(dir)
    File.write!(Path.join(dir, "#{name}.yml"), yaml)
    on_exit(fn -> File.rm_rf(dir) end)
    dir
  end

  # Acknowledged, and yolox is a proven rknn conversion, so only the twin
  # rules are in play.
  defp rknn(model) do
    """
    experimental: true
    backend: rknn
    model:
    #{Enum.map_join(model, "\n", fn {key, path} -> "  #{key}: #{path}" end)}
    model_profile: yolox
    input_size: 416
    """
  end

  defp twin_error?(errors), do: Enum.any?(errors, &(&1 =~ "names no model.onnx"))

  test "the base reaches the board's libraries, and drains all three" do
    board = Cairn.Board.module()
    base = Cairn.Board.base()

    assert board.engine("rknn", base) == %{
             module: Cairn.Rockchip.Native,
             canary: "cairn-rockchip-probe"
           }

    assert board.engine("ort", base) == %{module: CairnOrt, canary: "cairn-detect"}
    assert board.decoder_backend("sw", base) == Cairn.Native
    assert board.decoder_backend("rkmpp", base) == Cairn.Rockchip.Native
    assert Drain.libraries() == [CairnOrt, Cairn.Rockchip.Native, Cairn.Native]
  end

  test "an rkmpp camera decodes on the board, opened through the base's host" do
    detect = [stream_params: %{min_score: %{}, motion_json: nil}, decoder: "rkmpp"]
    spec = DetectChain.build(get_child(:tagger), %{id: "cam_a"}, detect)
    children = Map.new(spec.children, fn {name, element, _opts} -> {name, element} end)

    # Matched by `__struct__`: the structs exist only once the board is attached.
    assert %{__struct__: DecodeScale, host: Cairn.Native.Host} = children.decoder
    assert %{__struct__: Download} = children.download
  end

  # The generic board's rows are paired in core's config_test.exs; this is rknn's,
  # whose descriptor is the board crate's.
  test "the rknn capability booleans match the board crate's source" do
    [[_, fused, dynamic]] =
      Regex.scan(
        ~r/name: "rknn",\s*capabilities: Capabilities \{\s*supports_fused_nms: (\w+),\s*supports_dynamic_shapes: (\w+),/,
        File.read!(Path.expand("../../native/cairn_rockchip/src/rknn.rs", __DIR__))
      )

    caps = Profile.capabilities("rknn")
    assert caps.fused_nms == (fused == "true")
    assert caps.dynamic_shapes == (dynamic == "true")
  end

  # A key the base never asks about (an alias, a misspelling) is a dead
  # verdict, and a contract the board omits reads as unlisted, not measured.
  test "rknn's verdicts are keyed by exactly the base's decode contracts" do
    %{conversions: %{contracts: contracts}} = Profile.capabilities("rknn")
    assert Enum.sort(Map.keys(contracts)) == Enum.sort(Profile.contracts())
  end

  @v9_url "https://github.com/bbangert/cairn-models/releases/download/rk3566-yolov9-1/"
  @yolox_url "https://github.com/bbangert/cairn-nvr/releases/download/models-rk3566-1/"

  # {sha256, file, own family, twin, input_size, budget}. A twin is a baked
  # path, or the {sha256, file} the store fetches.
  @ladder [
    {"818de1e1fb35cc926120072d6293824ed376233987a3784e872dd9ce705c9972", "yolov9_m_640_i8.rknn",
     nil,
     {"bd3721696008a7926733cd2acaf3891db107fb3f746d9d088dd701e3a036bf96", "yolov9_m_640.onnx"},
     640, 3.75},
    {"bde9b5161157e3c3b553151d05f41d12c1db54fb65d39fc7f43284b51b323c55", "yolov9_s_640_i8.rknn",
     nil,
     {"cb0df642b54f5ff738d17d51208027aa5ed4df40be66bccc43bd4adcefc0baa5", "yolov9_s_640.onnx"},
     640, 11.25},
    {"c61524bca75d6f5df3fd255c8f27b5eaca544c94cbd05d4ce835a82a48733282", "yolox_s_640_i8.rknn",
     "yolox", "models/yolox_s.onnx", 640, 13.125},
    {"473e124391b35086982345694b477b709d687e640afd8cf475ec5e67f8add8ae", "yolov9_t_640_i8.rknn",
     nil,
     {"774f969eed6930830400e5297441066c8a1d3f120810670fb9b07fca8ee489d5", "yolov9_t_640.onnx"},
     640, 20.625},
    {"c58256dfc09f20cddafb1e97f6dc6127d83a0a41453a4e3c3de2de2416894409",
     "yolov9_t_640x384_i8.rknn", nil,
     {"3aa47d41705a1dce2879b39fa7ad40a9e042d6303f737fdc398f2a09ffd9d1c3",
      "yolov9_t_640x384.onnx"}, "640x384", 28.125}
  ]

  @yolox_ladder [
    {"c61524bca75d6f5df3fd255c8f27b5eaca544c94cbd05d4ce835a82a48733282", "yolox_s_640_i8.rknn",
     nil, "models/yolox_s.onnx", 640, 11.25},
    {"832df464bc84259d8d612bb7e9d4f6dd8573acb94f9847e051cce4c438c78304", "yolox_tiny_416_i8.rknn",
     nil, "models/yolox_tiny.onnx", 416, 24.375}
  ]

  defp url("yolox" <> _ = file), do: @yolox_url <> file
  defp url(file), do: @v9_url <> file

  defp assert_ladder(profile, rungs) do
    assert length(profile.model_ladder) == length(rungs)

    for {rung, {sha256, file, family, twin, size, budget}} <-
          Enum.zip(profile.model_ladder, rungs) do
      assert %{sha256: ^sha256, model_profile: ^family, input_size: ^size, pack: nil} = rung
      assert rung.engine_budget == budget
      assert rung.url == url(file)

      case twin do
        {twin_sha256, twin_file} ->
          assert %{model: model, twin_sha256: ^twin_sha256} = rung
          assert model == %{}
          assert rung.twin_url == url(twin_file)

        path ->
          assert %{model: %{"onnx" => ^path}, twin_sha256: nil, twin_url: nil} = rung
      end
    end
  end

  defp release_profile(name) do
    assert {:ok, config, []} = Config.from_map(%{"data_dir" => "tmp/cfg_test"})
    config.profiles[name]
  end

  test "rk3566-tier1: the YOLOv9 ladder with yolox_s inside it, fetched with its twins" do
    profile = release_profile("rk3566-tier1")

    assert %{tier: 1, experimental: true, backend: "rknn", decoder: "rkmpp"} = profile
    assert profile.model_profile == "yolov9split"
    assert profile.supported_cameras == 15
    assert_ladder(profile, @ladder)
  end

  test "rk3566-tier1-yolox: the YOLOX ladder rk3566-tier1 was" do
    profile = release_profile("rk3566-tier1-yolox")

    assert %{tier: 1, experimental: true, backend: "rknn", decoder: "rkmpp"} = profile
    assert profile.model_profile == "yolox"
    assert profile.supported_cameras == 13
    assert_ladder(profile, @yolox_ladder)
  end

  # yolox_s is in both profiles, and is fetched once.
  test "the store's set is every file both profiles fetch, each once" do
    expected =
      for {sha256, file, _family, twin, _size, _budget} <- @yolox_ladder ++ @ladder,
          entry <- [{sha256, file, false} | fetched_twin(twin)],
          uniq: true,
          do: entry

    entries = Profile.fetch_entries(Config.release_profile_dirs())

    assert Enum.sort(Enum.map(entries, &{&1.sha256, &1.name, &1.twin})) == Enum.sort(expected)
  end

  defp fetched_twin({sha256, file}), do: [{sha256, file, true}]
  defp fetched_twin(_path), do: []

  # Every fetched file as its own path, so the resolved rung reads off the
  # native config.
  defp store do
    dir = Path.join(System.tmp_dir!(), "cairn_rk_store_#{System.unique_integer([:positive])}")
    File.mkdir_p!(dir)
    on_exit(fn -> File.rm_rf(dir) end)

    for %{sha256: sha256, twin: twin?} <- Profile.fetch_entries(Config.release_profile_dirs()) do
      File.cp!(if(twin?, do: @stub_onnx, else: @stub_rknn), Path.join(dir, sha256))
    end

    {dir, fn sha256 -> {:ok, Path.join(dir, sha256)} end}
  end

  defp fleet(profile, n) do
    cameras =
      for i <- 1..n, do: %{"id" => "cam_#{i}", "rtsp_url" => "rtsp://h/#{i}", "plugin" => "det"}

    %{map(profile, []) | "cameras" => cameras}
  end

  test "rk3566-tier1 runs the first rung the fleet fits, on the store's files" do
    {dir, verified} = store()

    for {cameras, rung} <- [{2, 1}, {3, 2}, {6, 2}, {7, 3}, {11, 4}, {12, 5}, {15, 5}] do
      {sha256, _file, family, twin, size, _budget} = Enum.at(@ladder, rung - 1)

      twin =
        case twin do
          {twin_sha256, _twin_file} -> Path.join(dir, twin_sha256)
          path -> path
        end

      assert {:ok, config, _warnings} =
               Config.from_map(fleet("rk3566-tier1", cameras), artifact: verified)

      assert {:ok, native} = Config.native_model_config(config)

      assert %{model: model, cpu_twin: ^twin, input_size: ^size, model_profile: profile} = native
      assert model == Path.join(dir, sha256), "#{cameras} cameras"
      assert profile == (family || "yolov9split")
    end

    assert {:error, [error]} = Config.from_map(fleet("rk3566-tier1", 16), artifact: verified)
    assert error =~ "16 cameras exceed supported_cameras 15"
  end

  test "rk3566-tier1 is refused while a rung is missing, and warns while a twin is" do
    {_dir, verified} = store()
    {rect, _, _, {rect_twin, _}, _, _} = List.last(@ladder)
    {_, _, _, {m_twin, _}, _, _} = hd(@ladder)

    state = fn sha256 ->
      if sha256 == rect, do: {:missing, "timeout"}, else: verified.(sha256)
    end

    assert {:error, [error]} = Config.from_map(map("rk3566-tier1", []), artifact: state)

    assert error ==
             "plugin det: profile rk3566-tier1 needs yolov9_t_640x384_i8.rknn (ladder rung 5), " <>
               "not downloaded yet: the last fetch failed: timeout — the download is retried " <>
               "until it succeeds; no camera can run on this group before then"

    # A missing twin only costs the resolved rung's health baseline.
    state = fn sha256 ->
      if sha256 in [m_twin, rect_twin], do: {:missing, "timeout"}, else: verified.(sha256)
    end

    assert {:ok, config, warnings} = Config.from_map(map("rk3566-tier1", []), artifact: state)
    assert {:ok, native} = Config.native_model_config(config)
    refute Map.has_key?(native, :cpu_twin)

    assert Enum.filter(warnings, &(&1 =~ "CPU twin")) == [
             "profile rk3566-tier1: CPU twin yolov9_m_640.onnx, not downloaded yet: the last " <>
               "fetch failed: timeout — rknn will load and detect, but its health cannot be " <>
               "judged against the CPU until it is"
           ]
  end

  # Rule 2 of the capability table, which needs rknn on the menu.
  test "rknn plus an unproven conversion demands experimental: true, as a boolean" do
    dir = Path.join(@fixtures, "profiles/rknn-caps-bad")
    assert {:error, errors} = Config.from_map(map("none", [dir]))

    rknn_errors = Enum.filter(errors, &(&1 =~ "is not a proven rknn conversion"))

    # The family the operator wrote, not its canonical: yolo11 and yolo26
    # are refused by name, not as "yolov8". The reasons' own wording is
    # pinned in test/cairn/rockchip/board_test.exs.
    expected =
      for {where, family} <- [
            {"rknn-rfdetr", "rfdetr"},
            {"rknn-truthy-experimental", "rfdetr"},
            {"rknn-yolov10", "yolov10"},
            {"rknn-whole-head", "yolo11"},
            {"rknn-yolo26", "yolo26"},
            # a rung's own family, over a profile whose family is proven
            {"rknn-rung: model_ladder rung 1", "yolo11"}
          ] do
        {canonical, _row} = Profile.family(family)
        {:unproven, why} = Capabilities.conversion(Profile.capabilities("rknn"), canonical)

        "profile #{where}: model_profile #{family} is not a proven rknn conversion: " <>
          "#{why} — experimental: true loads it regardless " <>
          "(measurements: https://github.com/bbangert/cairn-rockchip/blob/main/tools/rknn-export/README.md)"
      end

    assert Enum.sort(rknn_errors) == Enum.sort(expected)

    assert Enum.any?(
             errors,
             &(&1 =~ "profile rknn-truthy-experimental: experimental must be true or false")
           )

    fused = {"fusednet", "fusednet", %{families: [], nms: :fused}}
    acc = %{errors: [], warnings: []}
    rknn = {"rknn", Profile.capabilities("rknn")}

    assert %{errors: [error]} = Profile.check_capabilities(acc, "profile s", rknn, true, fused)

    assert error =~ "profile s: rknn backend requires an NMS-free family or host-side-NMS"
  end

  test "a proven conversion satisfies rule 2; the acknowledgement loads with its reason" do
    dir = Path.join(@fixtures, "profiles/rknn-caps")

    assert {:ok, config, [warning]} =
             Config.from_map(%{"data_dir" => "tmp/cfg_test", "profile_dirs" => [dir]})

    assert warning =~
             "profile rknn-acknowledged: experimental: true loads model_profile yolov10, " <>
               "which is not a proven rknn conversion: its end-to-end output detects nothing"

    assert config.profiles["rknn-acknowledged"].experimental

    for name <- ~w(rknn-yolox rknn-split rknn-yolov9split rknn-yolo26split) do
      refute config.profiles[name].experimental, name
    end
  end

  test "rknn needs a twin: none is an error, a missing file a warning" do
    dir = profile_dir("rk", rknn(rknn: @stub_rknn))
    assert {:error, errors} = Config.from_map(map("rk", [dir]))
    assert twin_error?(errors)

    dir = profile_dir("rk", rknn(rknn: @stub_rknn, onnx: "gone.onnx"))
    assert {:ok, _config, warnings} = Config.from_map(map("rk", [dir]))

    assert Enum.any?(
             warnings,
             &(&1 =~ "CPU twin gone.onnx does not exist" and &1 =~ "cannot be judged")
           )

    dir = profile_dir("rk", rknn(rknn: @stub_rknn, onnx: @stub_onnx))
    assert {:ok, config, warnings} = Config.from_map(map("rk", [dir]))
    refute Enum.any?(warnings, &(&1 =~ "CPU twin"))

    assert {:ok, %{model: @stub_rknn, cpu_twin: @stub_onnx, backend: "rknn"}} =
             Config.native_model_config(config)
  end

  test "an ort profile carries no twin and needs none" do
    dir = profile_dir("o", "backend: ort\nmodel:\n  onnx: #{@stub_onnx}\n")
    assert {:ok, config, _warnings} = Config.from_map(map("o", [dir], %{}))
    assert {:ok, native} = Config.native_model_config(config)
    refute Map.has_key?(native, :cpu_twin)
  end

  test "every ladder rung must name a twin" do
    dir =
      profile_dir("ladder", """
      tier: 1
      experimental: true
      backend: rknn
      model_profile: yolox
      model_ladder:
        - model:
            rknn: #{@stub_rknn}
          input_size: 640
          engine_budget: 17
        - model:
            rknn: #{@stub_rknn}
            onnx: #{@stub_onnx}
          input_size: 416
          engine_budget: 75
      supported_cameras: 40
      """)

    assert {:error, errors} = Config.from_map(map("ladder", [dir]))
    assert Enum.any?(errors, &(&1 =~ "but ladder rung 1 names no model.onnx"))
    refute Enum.any?(errors, &(&1 =~ "ladder rung 2 names no model.onnx"))
  end

  test "a ladder's resolved rung naming a missing twin file only warns" do
    dir =
      profile_dir("ladder", """
      tier: 1
      experimental: true
      backend: rknn
      model_profile: yolox
      model_ladder:
        - model:
            rknn: #{@stub_rknn}
            onnx: gone.onnx
          input_size: 640
          engine_budget: 17
        - model:
            rknn: #{@stub_rknn}
            onnx: #{@stub_onnx}
          input_size: 416
          engine_budget: 75
      supported_cameras: 4
      """)

    assert {:ok, _config, warnings} = Config.from_map(map("ladder", [dir]))
    assert Enum.any?(warnings, &(&1 =~ "CPU twin gone.onnx does not exist"))
  end

  describe "the decode library on the Rockchip board" do
    setup do
      :persistent_term.put(@control, %{test: self()})
      on_exit(fn -> :persistent_term.erase(@control) end)
      %{id: "rk_#{System.unique_integer([:positive])}"}
    end

    defp start_host(decoder) do
      name = :"host_#{System.unique_integer([:positive])}"

      opts = [
        name: name,
        native_module: NativeStub,
        ort_module: Cairn.CairnOrtStub,
        canary_module: Cairn.CanaryStub,
        config: %{model: "m.onnx", backend: "qnn", decoder: decoder}
      ]

      start_supervised!({Host, opts}, id: name)
      start_supervised!({Health, host: name}, id: Health.name(name))
      name
    end

    test "rkmpp and sw each refuse the other's chain", %{id: id} do
      for {decoder, foreign} <- [{"rkmpp", Cairn.Native}, {"sw", Cairn.Rockchip.Native}] do
        host = start_host(decoder)
        assert_receive {:init, _config}

        assert {:error, {:config, message}} =
                 Host.open_decoder(host, id, %{}, {2560, 1920}, foreign)

        assert message =~ "(#{decoder})"
      end

      refute_received {:open_decoder, _camera_id, _params}
    end

    test "auto and sw are one library, so an sw chain opens under either", %{id: id} do
      for decoder <- ["auto", "sw"] do
        host = start_host(decoder)
        assert_receive {:init, _config}

        assert {:ok, %{module: NativeStub}} =
                 Host.open_decoder(host, id, %{}, {2560, 1920}, Cairn.Native)
      end
    end
  end
end
