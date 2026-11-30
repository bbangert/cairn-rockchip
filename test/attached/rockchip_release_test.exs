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

  @rungs [
    {"c61524bca75d6f5df3fd255c8f27b5eaca544c94cbd05d4ce835a82a48733282", "yolox_s_640_i8.rknn",
     "models/yolox_s.onnx", 640, 11.25},
    {"832df464bc84259d8d612bb7e9d4f6dd8573acb94f9847e051cce4c438c78304", "yolox_tiny_416_i8.rknn",
     "models/yolox_tiny.onnx", 416, 24.375}
  ]

  test "rk3566-tier1: two fetched Apache rungs with their twins, and the store's set" do
    assert {:ok, config, []} = Config.from_map(%{"data_dir" => "tmp/cfg_test"})
    profile = config.profiles["rk3566-tier1"]
    assert %{tier: 1, experimental: true, backend: "rknn", decoder: "rkmpp"} = profile
    assert profile.supported_cameras == 13
    url = "https://github.com/bbangert/cairn-nvr/releases/download/models-rk3566-1/"
    assert length(profile.model_ladder) == length(@rungs)

    for {rung, {sha256, file, twin, size, budget}} <- Enum.zip(profile.model_ladder, @rungs) do
      assert %{sha256: ^sha256, model: %{"onnx" => ^twin}, input_size: ^size} = rung
      assert rung.url == url <> file
      assert rung.engine_budget == budget
      assert rung.pack == nil
    end

    entries = Profile.fetch_entries(Config.release_profile_dirs())

    assert Enum.map(entries, &{&1.sha256, &1.name}) ==
             Enum.map(@rungs, &{elem(&1, 0), elem(&1, 1)})
  end

  test "rk3566-tier1 runs on the store's files, and is refused while one is missing" do
    verified = fn _sha256 -> {:ok, @stub_rknn} end

    assert {:ok, config, _warnings} =
             Config.from_map(map("rk3566-tier1", []), artifact: verified)

    assert {:ok, %{model: @stub_rknn, cpu_twin: "models/yolox_s.onnx", input_size: 640}} =
             Config.native_model_config(config)

    [{tiny416, _, _, _, _}] = tl(@rungs)

    state = fn sha256 ->
      if sha256 == tiny416, do: {:missing, "timeout"}, else: verified.(sha256)
    end

    assert {:error, [error]} = Config.from_map(map("rk3566-tier1", []), artifact: state)

    assert error ==
             "plugin det: profile rk3566-tier1 needs yolox_tiny_416_i8.rknn (ladder rung 2), " <>
               "not downloaded yet: the last fetch failed: timeout — the download is retried " <>
               "until it succeeds; no camera can run on this group before then"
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
